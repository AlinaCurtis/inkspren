use crate::driver::{self, Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use crate::model::{RuntimeModel, E};
use inkspren_core::gguf::{T_Q4_K, T_Q5_K, T_Q6_K};
use inkspren_core::policy::Compiled;
use crate::{Result, Tokenizer};
use std::sync::Arc;

const MAX_SHARED_BYTES: usize = 48 * 1024;
const MAX_WEIGHT_WORDS: usize = 16 * 1024 * 1024 / size_of::<f32>();

pub(crate) struct Head {
    evaluate: Function,
    write: Function,
    verify: Function,
    weights: Buffer<f32>,
    directions: Buffer<f32>,
    typed: Buffer<f32>,
    scores: Buffer<f32>,
    verdict: Buffer<u32>,
    shape: [u32; 4],
    shared_bytes: u32,
    group: Option<(u32, u32)>,
}

impl Head {
    pub(crate) fn attach_from_json(
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        tokenizer: &Tokenizer,
        path: &str,
    ) -> Result<Box<Self>> {
        let json = std::fs::read_to_string(path).map_err(|source| {
            crate::ImplantGpuError::PolicyReadIo {
                path: path.into(),
                source,
            }
        })?;
        let policy = inkspren_core::policy::Policy::parse(&json).map_err(|source| {
            crate::ImplantGpuError::PolicyParseFailed {
                path: path.into(),
                source,
            }
        })?;
        let compiled = policy.compiled();
        let layout = workspace(
            [
                compiled.inputs,
                compiled.rules,
                compiled.gates,
                compiled.outputs,
            ],
            std::array::from_fn(|i| compiled.matrices[i].len()),
        )?;
        let widths = &compiled.groups;
        if widths.is_empty()
            || widths.iter().any(|&n| !(1..=26).contains(&n))
            || widths.iter().sum::<usize>() != compiled.outputs
        {
            return Err(crate::ImplantGpuError::UnsupportedPolicyFields.into());
        }
        let codes = code_ids(tokenizer, *widths.iter().max().unwrap(), model.n_vocab)?;
        Ok(Box::new(Self::new(stream, model, compiled, layout, &codes)?))
    }

    fn new(
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        compiled: &Compiled,
        layout: Layout,
        codes: &[u32],
    ) -> Result<Self> {
        let shape = [
            compiled.inputs,
            compiled.rules,
            compiled.gates,
            compiled.outputs,
        ];
        let tensor = model.g.tensor("output.weight");
        let direction_symbol = match tensor.ty {
            T_Q4_K => "k_policy_q4_directions",
            T_Q5_K => "k_policy_q5_directions",
            T_Q6_K => "k_policy_q6_directions",
            _ => return Err(crate::ImplantGpuError::UnsupportedPolicyOutputQuant.into()),
        };
        if codes.is_empty() || codes.len() > 26 || tensor.ne.first().copied() != Some(E as u64) {
            return Err(crate::ImplantGpuError::UnsupportedPolicyDirectionLayout.into());
        }
        let row_bytes = tensor.row_bytes() as usize;
        let mut packed = Vec::with_capacity(row_bytes * codes.len());
        for &code in codes {
            let start = code as usize * row_bytes;
            packed.extend_from_slice(
                model
                    .g
                    .bytes(tensor)
                    .get(start..start + row_bytes)
                    .ok_or(crate::ImplantGpuError::PolicyCodeOutOfVocab)?,
            );
        }
        let module = driver::load_module(
            stream.context(),
            include_bytes!(concat!(env!("OUT_DIR"), "/typed_policy.module")),
        )?;
        let expand = module.load_function(direction_symbol)?;
        let packed = stream.clone_htod(&packed)?;
        let mut directions = stream.alloc_zeros::<f32>(codes.len() * E)?;
        let embed = E as u32;
        let mut call = stream.launch_builder(&expand);
        call.arg(&packed).arg(&mut directions).arg(&embed);
        // The selected quantized rows and block size match this direction kernel.
        unsafe {
            call.launch(launch(
                codes.len() as u32,
                32,
                ((E + 32) * size_of::<f32>()) as u32,
            ))?;
        }
        let expanded = stream.clone_dtoh(&directions)?;
        if expanded.as_chunks::<E>().0.iter().any(|row| {
            let rms = (row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / E as f64).sqrt();
            !rms.is_finite() || (rms - 1.0).abs() > 1e-4
        }) {
            return Err(crate::ImplantGpuError::InvalidPolicyCodeRms.into());
        }
        let mut weights = stream.alloc_zeros::<f32>(layout.weight_words)?;
        let mut offset = 0;
        for matrix in &compiled.matrices {
            let end = offset + matrix.len();
            stream.memcpy_htod(matrix, &mut weights.slice_mut(offset..end))?;
            offset = end;
        }
        Ok(Self {
            evaluate: module.load_function("k_policy_eval")?,
            write: module.load_function("k_policy_residual")?,
            verify: module.load_function("k_policy_verify")?,
            weights,
            directions,
            typed: stream.alloc_zeros(shape[0].max(1))?,
            scores: stream.alloc_zeros(shape[3])?,
            verdict: stream.alloc_zeros(1)?,
            shape: shape.map(|n| n as u32),
            shared_bytes: layout.shared_bytes,
            group: None,
        })
    }

    fn evaluate(&mut self, stream: &Arc<Stream>, input: &[f32]) -> Result<()> {
        let [inputs, rules, gates, outputs] = self.shape;
        debug_assert_eq!(input.len(), inputs as usize);
        if !input.is_empty() {
            stream.memcpy_htod(input, &mut self.typed)?;
        }
        let mut call = stream.launch_builder(&self.evaluate);
        call.arg(&self.weights)
            .arg(&self.typed)
            .arg(&mut self.scores)
            .arg(&inputs)
            .arg(&rules)
            .arg(&gates)
            .arg(&outputs);
        // Validated packed affine layers and a single block's shared workspace.
        unsafe {
            call.launch(launch(1, 128, self.shared_bytes))?;
        }
        Ok(())
    }

    fn arm(&mut self, start: usize, width: usize) {
        assert!(self.group.replace((start as u32, width as u32)).is_none());
    }

    fn disarm(&mut self) -> bool {
        self.group.take().is_none()
    }

    #[cfg(all(any(feature = "rocm", feature = "cuda"), feature = "iq3"))]
    pub(crate) fn armed(&self) -> bool {
        self.group.is_some()
    }

    pub(crate) fn project(
        &mut self,
        stream: &Stream,
        activations: &mut Buffer<f32>,
        offset: usize,
    ) -> Result<()> {
        let Some((start, width)) = self.group.take() else {
            return Ok(());
        };
        let mut row = activations.slice_mut(offset..offset + E);
        let embed = E as u32;
        let mut call = stream.launch_builder(&self.write);
        call.arg(&self.scores)
            .arg(&self.directions)
            .arg(&mut row)
            .arg(&embed)
            .arg(&start)
            .arg(&width);
        // Exactly one live post-norm row and one validated group of policy scores.
        unsafe {
            call.launch(launch(1, 128, 0))?;
        }
        Ok(())
    }

    pub(crate) fn verify(
        &mut self,
        stream: &Arc<Stream>,
        activations: &Buffer<f32>,
        logits: usize,
        count: usize,
        winner: u32,
    ) -> Result<()> {
        if winner as usize >= count {
            return Err(crate::ImplantGpuError::InvalidPolicySelectorId.into());
        }
        let values = activations.slice(logits..logits + count);
        let count = count as u32;
        let mut call = stream.launch_builder(&self.verify);
        call.arg(&values)
            .arg(&mut self.verdict)
            .arg(&count)
            .arg(&winner);
        // Keep the full-vocabulary validity scan on device. This never chooses an ID.
        unsafe {
            call.launch(launch(1, 128, 0))?;
        }
        let mut verdict = [0];
        stream.memcpy_dtoh(&self.verdict, &mut verdict)?;
        if verdict[0] != 0 {
            Err(crate::ImplantGpuError::InvalidPolicyWinner.into())
        } else {
            Ok(())
        }
    }
}

fn launch(blocks: u32, threads: u32, shared_mem_bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes,
    }
}

struct Layout {
    weight_words: usize,
    shared_bytes: u32,
}

fn workspace([inputs, rules, gates, outputs]: [usize; 4], weights: [usize; 4]) -> Result<Layout> {
    let max_words = MAX_SHARED_BYTES / size_of::<f32>();
    if inputs > max_words
        || [rules, gates, outputs]
            .into_iter()
            .any(|n| n == 0 || n > max_words)
    {
        return Err(crate::ImplantGpuError::PolicyDimensionsOutOfBounds.into());
    }
    let expected = [
        rules * (inputs + 1),
        rules * (rules + 1),
        gates * (rules + inputs + 1),
        outputs * (gates + 1),
    ];
    let weight_words = expected.into_iter().sum();
    let bytes = (2 * rules + inputs + gates) * size_of::<f32>();
    if bytes > MAX_SHARED_BYTES || weight_words > MAX_WEIGHT_WORDS || weights != expected {
        return Err(crate::ImplantGpuError::PolicyWorkspaceOverflow.into());
    }
    Ok(Layout {
        weight_words,
        shared_bytes: bytes as u32,
    })
}

fn code_ids(tokenizer: &Tokenizer, width: usize, n_vocab: usize) -> Result<Vec<u32>> {
    if !(1..=26).contains(&width) {
        return Err(crate::ImplantGpuError::PolicyCategoryRangeUnsupported.into());
    }
    let mut codes = Vec::with_capacity(width);
    for byte in b'A'..b'A' + width as u8 {
        let data = [byte];
        let text = std::str::from_utf8(&data)?;
        let ids = tokenizer.encode(text, false);
        let &[id] = ids.as_slice() else {
            return Err(crate::ImplantGpuError::PolicyCodeNotSingleToken.into());
        };
        if id as usize >= n_vocab
            || tokenizer.is_special(id)
            || tokenizer.decode_bytes(id) != data
            || codes.contains(&id)
        {
            return Err(crate::ImplantGpuError::PolicyCodeNotDistinctOrdinary.into());
        }
        codes.push(id);
    }
    Ok(codes)
}

#[test]
fn workspace_checks_derived_sizes_before_upload() {
    assert_eq!(
        workspace([35, 21, 341, 32], [756, 462, 19_437, 10_944])
            .unwrap()
            .shared_bytes,
        (42 + 35 + 341) * 4
    );
    assert!(workspace([35, 21, 341, 32], [757, 461, 19_437, 10_944]).is_err());
    assert!(workspace([usize::MAX, 1, 1, 1], [0; 4]).is_err());
    assert!(workspace([1, 1, 0, 1], [0; 4]).is_err());
    assert_eq!(
        workspace([0, 1, 1, 1], [1, 2, 2, 2]).unwrap().shared_bytes,
        12
    );
    assert!(workspace([1, 1, 12288, 1], [0; 4]).is_err());
}

pub struct NativePolicy {
    engine: crate::Engine,
    tokenizer: Tokenizer,
    codes: Vec<u32>,
    widths: Vec<usize>,
}

impl NativePolicy {
    pub fn load(model_path: &str, compiled: &Compiled) -> Result<Self> {
        use crate::{cache::Encoding, reload, Engine, Profile, SessionKind};
        use inkspren_core::guidance::Guidance;

        let layout = workspace(
            [
                compiled.inputs,
                compiled.rules,
                compiled.gates,
                compiled.outputs,
            ],
            std::array::from_fn(|i| compiled.matrices[i].len()),
        )?;
        let widths = &compiled.groups;
        if widths.is_empty()
            || widths.iter().any(|&n| !(1..=26).contains(&n))
            || widths.iter().sum::<usize>() != compiled.outputs
        {
            return Err(crate::ImplantGpuError::UnsupportedPolicyFields.into());
        }
        let mut engine = Engine::load_encoded(
            model_path,
            None,
            driver::device_ordinal()?,
            SessionKind::Command,
            Guidance::Hidden,
            Profile::Fast,
            reload::Placement::Untracked,
            Encoding::Fp16,
        )?;
        if engine.guidance() != Guidance::Hidden {
            return Err(crate::ImplantGpuError::PolicyRequiresHiddenGuidance.into());
        }
        crate::report_policy(&engine);
        let tokenizer = Tokenizer::load(&engine.model.g);
        let codes = code_ids(
            &tokenizer,
            *widths.iter().max().unwrap(),
            engine.model.n_vocab,
        )?;
        let head = Head::new(
            &engine.device.stream,
            &engine.model,
            compiled,
            layout,
            &codes,
        )?;
        engine.device.policy_head = Some(Box::new(head));
        Ok(Self {
            engine,
            tokenizer,
            codes,
            widths: widths.clone(),
        })
    }

    pub fn decide(&mut self, typed: &[f32], prompt: &str) -> Result<Vec<usize>> {
        use crate::{InferenceSession, Session, Stats};
        let mut ids = self.tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>", true);
        ids.extend(self.tokenizer.encode(prompt, false));
        ids.extend(
            self.tokenizer
                .encode("<|end_message|><|message_model|><|content_text|>", true),
        );
        let mut session = Session {
            engine: &mut self.engine,
            eos: self.tokenizer.eos,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        };
        let device = &mut session.engine.device;
        device
            .policy_head
            .as_mut()
            .unwrap()
            .evaluate(&device.stream, typed)?;
        let n_vocab = session.engine.model.n_vocab;
        let arena = session.engine.arena;
        let mut choices = Vec::with_capacity(self.widths.len());
        let mut start = 0;
        for (field, &width) in self.widths.iter().enumerate() {
            session.reset()?;
            session
                .engine
                .device
                .policy_head
                .as_mut()
                .unwrap()
                .arm(start, width);
            let result = session.prefill(&ids, true);
            let fired = session.engine.device.policy_head.as_mut().unwrap().disarm();
            let winner = result?.expect("a greedy prefill returns the policy winner");
            if !fired {
                return Err(crate::ImplantGpuError::PolicyReadoutNotExecuted.into());
            }
            session
                .engine
                .device
                .verify_policy(arena, n_vocab, winner)?;
            let choice = category(&self.codes[..width], winner, field)?;
            let _ = session
                .engine
                .device
                .record_policy_verdict(choice as f32);
            choices.push(choice);
            start += width;
        }
        Ok(choices)
    }
}

fn category(codes: &[u32], winner: u32, field: usize) -> Result<usize> {
    codes
        .iter()
        .position(|&code| code == winner)
        .ok_or_else(|| crate::ImplantGpuError::PolicyOffCodeWinner { winner, field }.into())
}

#[test]
fn off_code_and_wrong_field_codes_are_rejected() {
    assert_eq!(category(&[45, 37], 37, 1).unwrap(), 1);
    assert!(category(&[45], 37, 1).is_err());
    assert!(category(&[45, 37], 126311, 1).is_err());
}
