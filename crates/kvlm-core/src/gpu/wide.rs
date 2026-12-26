//! Matrices shared by a whole workgroup (VK_NV_cooperative_matrix2), which wgpu does not offer.
//!
//! wgpu can still switch the feature on and accept finished SPIR-V. So attention_wide.wgsl is
//! compiled as usual, and [`compile`] then puts matrix instructions into its placeholders.

#[cfg(target_vendor = "apple")]
pub use apple::{compile, compile_product, open};
#[cfg(not(target_vendor = "apple"))]
pub use vulkan::{compile, compile_product, open};

/// The sizes in attention_wide.wgsl: tokens and positions at a time, and values per head.
pub struct Shape {
    pub tokens: u32,
    pub span: u32,
    pub values: u32,
}

/// Metal has no such matrices, and its build of wgpu cannot write SPIR-V.
#[cfg(target_vendor = "apple")]
mod apple {
    pub fn open(
        _: &wgpu::Adapter,
        _: &wgpu::DeviceDescriptor,
    ) -> Option<(wgpu::Device, wgpu::Queue)> {
        None
    }
    pub fn compile(_: &str, _: &[u32], _: &super::Shape) -> Result<Vec<u32>, String> {
        Err("only for Vulkan".into())
    }
    pub fn compile_product(_: &str, _: &[u32]) -> Result<Vec<u32>, String> {
        Err("only for Vulkan".into())
    }
}

#[cfg(not(target_vendor = "apple"))]
mod vulkan {
    use super::Shape;
    use wgpu::naga;

    /// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV` from the Vulkan headers.
    #[repr(C)]
    struct Features {
        kind: u32,
        next: *mut std::ffi::c_void,
        /// Workgroup scope, flexible dimensions, reductions, conversions, operations per element,
        /// tensor addressing, and one that is not needed here.
        on: [u32; 7],
    }

    /// Open the adapter with the feature switched on. `None` if it does not have it, or on failure.
    pub fn open(
        adapter: &wgpu::Adapter,
        desc: &wgpu::DeviceDescriptor,
    ) -> Option<(wgpu::Device, wgpu::Queue)> {
        use ash::vk;
        const NAME: &std::ffi::CStr = c"VK_NV_cooperative_matrix2";
        let mut features = Features {
            kind: 1000593000,
            next: std::ptr::null_mut(),
            on: [0; 7],
        };
        // SAFETY: the structure is the one from the Vulkan headers, it lives until the device exists,
        // and only features that the device reports are switched on.
        unsafe {
            let hal = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
            if !hal.physical_device_capabilities().supports_extension(NAME) {
                return None;
            }
            let mut all = vk::PhysicalDeviceFeatures2 {
                p_next: (&raw mut features).cast(),
                ..Default::default()
            };
            hal.shared_instance()
                .raw_instance()
                .get_physical_device_features2(hal.raw_physical_device(), &mut all);
            if features.on[..6] != [1; 6] {
                return None;
            }
            features = Features {
                kind: features.kind,
                next: std::ptr::null_mut(),
                on: [1, 1, 1, 1, 1, 1, 0],
            };
            let chain = (&raw const features).cast();
            let device = hal
                .open_with_callback(
                    desc.required_features,
                    &desc.required_limits,
                    &desc.memory_hints,
                    Some(Box::new(move |args| {
                        args.extensions.push(NAME);
                        args.create_info.p_next = chain;
                    })),
                )
                .ok()?;
            drop(hal);
            adapter.create_device_from_hal(device, desc).ok()
        }
    }

    /// Compile attention_wide.wgsl to SPIR-V, with its matrix instructions. `bindings` are the binding
    /// numbers in use, in order: wgpu numbers them without gaps.
    pub fn compile(source: &str, bindings: &[u32], shape: &Shape) -> Result<Vec<u32>, String> {
        splice(&translate(source, bindings)?, shape)
    }

    /// The same for matmul_lanes.wgsl.
    pub fn compile_product(source: &str, bindings: &[u32]) -> Result<Vec<u32>, String> {
        splice_product(&translate(source, bindings)?)
    }

    fn translate(source: &str, bindings: &[u32]) -> Result<Vec<u32>, String> {
        use naga::{back::spv, proc::BoundsCheckPolicy, valid};
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| e.emit_to_string(source))?;
        let place = |(i, b): (usize, &u32)| {
            let info = spv::BindingInfo {
                descriptor_set: 0,
                binding: i as u32,
                binding_array_size: None,
                external_texture: false,
            };
            (
                naga::ResourceBinding {
                    group: 0,
                    binding: *b,
                },
                info,
            )
        };
        let unchecked = BoundsCheckPolicy::Unchecked;
        let options = spv::Options {
            lang_version: (1, 3),
            // Keeps the names, by which `splice` finds its places.
            flags: spv::WriterFlags::DEBUG,
            binding_map: bindings.iter().enumerate().map(place).collect(),
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                index: unchecked,
                buffer: unchecked,
                image_load: unchecked,
                binding_array: unchecked,
            },
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            force_loop_bounding: false,
            emit_int_div_checks: false,
            ..Default::default()
        };
        spv::write_vec(&module, &info, &options, None).map_err(|e| e.to_string())
    }

    /// Opcodes, from the SPIR-V specification, SPV_KHR_cooperative_matrix,
    /// SPV_NV_cooperative_matrix2 and SPV_NV_tensor_addressing.
    mod op {
        pub const NAME: u32 = 5;
        pub const EXTENSION: u32 = 10;
        pub const MEMORY_MODEL: u32 = 14;
        pub const ENTRY_POINT: u32 = 15;
        pub const CAPABILITY: u32 = 17;
        pub const TYPE_BOOL: u32 = 20;
        pub const TYPE_INT: u32 = 21;
        pub const TYPE_FLOAT: u32 = 22;
        pub const TYPE_POINTER: u32 = 32;
        pub const CONSTANT_FALSE: u32 = 42;
        pub const CONSTANT: u32 = 43;
        pub const CONSTANT_COMPOSITE: u32 = 44;
        pub const CONSTANT_NULL: u32 = 46;
        pub const FUNCTION: u32 = 54;
        pub const FUNCTION_CALL: u32 = 57;
        pub const VARIABLE: u32 = 59;
        pub const LOAD: u32 = 61;
        pub const STORE: u32 = 62;
        pub const ACCESS_CHAIN: u32 = 65;
        pub const CONSTRUCT: u32 = 80;
        pub const EXTRACT: u32 = 81;
        pub const INSERT: u32 = 82;
        pub const NARROW: u32 = 113;
        pub const FLOAT_CONVERT: u32 = 115;
        pub const ADD: u32 = 129;
        pub const MULTIPLY: u32 = 133;
        pub const SHIFT_RIGHT: u32 = 194;
        pub const LABEL: u32 = 248;
        pub const TYPE_MATRIX: u32 = 4456;
        pub const MULTIPLY_ADD: u32 = 4459;
        pub const CONVERT_USE: u32 = 5293;
        pub const REDUCE: u32 = 5366;
        pub const LOAD_TENSOR: u32 = 5367;
        pub const STORE_TENSOR: u32 = 5368;
        pub const PER_ELEMENT: u32 = 5369;
        pub const TYPE_LAYOUT: u32 = 5370;
        pub const TYPE_VIEW: u32 = 5371;
        pub const CREATE_LAYOUT: u32 = 5372;
        pub const LAYOUT_SIZE: u32 = 5373;
        pub const LAYOUT_SLICE: u32 = 5375;
        pub const CREATE_VIEW: u32 = 5377;
    }

    fn put(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
        out.push((operands.len() as u32 + 1) << 16 | op);
        out.extend(operands);
    }

    /// Add an instruction with a result: its type, then its operands. Returns the result.
    fn instruction(
        out: &mut Vec<u32>,
        id: &mut impl FnMut() -> u32,
        op: u32,
        kind: u32,
        operands: &[u32],
    ) -> u32 {
        let result = id();
        put(out, op, &[&[kind, result], operands].concat());
        result
    }

    /// A string as SPIR-V words, ending in a zero byte.
    fn text(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.resize(bytes.len() / 4 * 4 + 4, 0);
        bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The instructions of a module as (opcode, operands).
    fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
        let mut code = vec![];
        let mut rest = &words[5..];
        while let Some(&first) = rest.first() {
            let (this, next) = rest.split_at((first >> 16) as usize);
            code.push((first & 0xffff, &this[1..]));
            rest = next;
        }
        code
    }

    /// Put a product of 8-bit integers in place of the calls of `product` in matmul_lanes.wgsl.
    ///
    /// The lanes build the two matrices element by element from registers. The driver turns this
    /// into nothing if the bytes come out of their words by shifts. With a bitcast to four bytes, or
    /// through a variable, it takes twice as long as the product itself.
    fn splice_product(words: &[u32]) -> Result<Vec<u32>, String> {
        let code = instructions(words);
        let kind = |op: u32, operands: &[u32]| {
            let found = code.iter().find(|(o, w)| *o == op && w[1..] == *operands);
            found.map(|(_, w)| w[0]).ok_or(format!("type {op} {operands:?} is not in the module"))
        };
        let name = text("product");
        let product = code.iter().find(|(o, w)| *o == op::NAME && w[1..] == name[..]);
        let product = product.ok_or("no product in the module")?.1[0];
        let (uint, int) = (kind(op::TYPE_INT, &[32, 0])?, kind(op::TYPE_INT, &[32, 1])?);
        let mut ids = words[3];
        let mut id = || {
            ids += 1;
            ids - 1
        };
        let mut types = vec![];
        let mut number = |v: u32| {
            let c = id();
            put(&mut types, op::CONSTANT, &[uint, c, v]);
            c
        };
        let [zero, one, two, subgroup, eight, sixteen, wide] = [0, 1, 2, 3, 8, 16, 32].map(&mut number);
        let shifts = [zero, eight, sixteen, number(24)];
        let byte = id();
        put(&mut types, op::TYPE_INT, &[byte, 8, 0]);
        // A matrix type, and its zeros.
        let mut matrix = |scalar, rows, columns, purpose| {
            let (t, zeros) = (id(), id());
            put(&mut types, op::TYPE_MATRIX, &[t, scalar, subgroup, rows, columns, purpose]);
            put(&mut types, op::CONSTANT_NULL, &[t, zeros]);
            (t, zeros)
        };
        let weights = matrix(byte, sixteen, wide, zero);
        let inputs = matrix(byte, wide, eight, one);
        let (sums, no_sums) = matrix(int, sixteen, eight, two);

        let mut out = words[..5].to_vec();
        let (mut started, mut declared) = (false, false);
        for &(o, w) in &code {
            if o != op::CAPABILITY && !started {
                started = true;
                // CooperativeMatrixKHR, VulkanMemoryModel, which it needs, and Int8.
                for c in [6022, 5345, 39] {
                    put(&mut out, op::CAPABILITY, &[c]);
                }
                put(&mut out, op::EXTENSION, &text("SPV_KHR_cooperative_matrix"));
                put(&mut out, op::EXTENSION, &text("SPV_KHR_vulkan_memory_model"));
            }
            if o == op::MEMORY_MODEL {
                put(&mut out, o, &[0, 3]); // Logical, Vulkan
                continue;
            }
            if o == op::FUNCTION && !declared {
                declared = true;
                out.extend(&types);
            }
            if o != op::FUNCTION_CALL || w[2] != product {
                put(&mut out, o, w);
                continue;
            }
            let mut fill = |(t, zeros): (u32, u32), vector: u32, words: u32| {
                let mut m = zeros;
                for k in 0..words {
                    let word = instruction(&mut out, &mut id, op::EXTRACT, uint, &[vector, k]);
                    for (j, shift) in shifts.iter().enumerate() {
                        let moved = instruction(&mut out, &mut id, op::SHIFT_RIGHT, uint, &[word, *shift]);
                        let element = instruction(&mut out, &mut id, op::NARROW, byte, &[moved]);
                        m = instruction(&mut out, &mut id, op::INSERT, t, &[element, m, k * 4 + j as u32]);
                    }
                }
                m
            };
            let a = fill(weights, w[3], 4);
            let b = fill(inputs, w[4], 2);
            const SIGNED: u32 = 15; // Both factors, the sums and the result.
            let r = instruction(&mut out, &mut id, op::MULTIPLY_ADD, sums, &[a, b, no_sums, SIGNED]);
            let mine = [0, 1, 2, 3].map(|k| instruction(&mut out, &mut id, op::EXTRACT, int, &[r, k]));
            put(&mut out, op::CONSTRUCT, &[&w[..2], &mine].concat());
        }
        out[3] = ids;
        Ok(out)
    }

    fn splice(words: &[u32], shape: &Shape) -> Result<Vec<u32>, String> {
        let code = instructions(words);
        let named = |name: &str| {
            let name = text(name);
            let found = code
                .iter()
                .find(|(o, w)| *o == op::NAME && w[1..] == name[..]);
            found
                .map(|(_, w)| w[0])
                .ok_or(format!("{name:?} is not in the module"))
        };
        let kind = |op: u32, operands: &[u32]| {
            let found = code.iter().find(|(o, w)| *o == op && w[1..] == *operands);
            found
                .map(|(_, w)| w[0])
                .ok_or(format!("type {op} {operands:?} is not in the module"))
        };
        let [queries, keys, values, parts] = ["qt", "kt", "vt", "parts"].map(named);
        let (queries, keys, values, parts) = (queries?, keys?, values?, parts?);
        let (start, walk, finish) = (named("start")?, named("walk")?, named("finish")?);
        let (score, highest, raise) = (named("score")?, named("highest")?, named("raise")?);
        let (weigh, first, decay, close) = (
            named("weigh")?,
            named("first")?,
            named("decay")?,
            named("close")?,
        );
        let main = code
            .iter()
            .find(|(o, _)| *o == op::ENTRY_POINT)
            .ok_or("no entry point")?
            .1[1];
        let (int, half, single) = (
            kind(op::TYPE_INT, &[32, 0])?,
            kind(op::TYPE_FLOAT, &[16])?,
            kind(op::TYPE_FLOAT, &[32])?,
        );

        let mut ids = words[3];
        let mut id = || {
            ids += 1;
            ids - 1
        };
        let mut types = vec![];
        const WORKGROUP: u32 = 2;
        let numbers = [
            0,
            1,
            WORKGROUP,
            shape.tokens,
            shape.span,
            shape.values,
            1 << 20,
        ];
        let [zero, one, two, tokens, span, width, many] = numbers.map(|v| {
            let c = id();
            put(&mut types, op::CONSTANT, &[int, c, v]);
            c
        });
        let workgroup = two;
        // A matrix type. Its use is 0 or 1 for the factors of a product, and 2 for sums.
        let mut matrix = |scalar, rows, columns, purpose| {
            let t = id();
            put(
                &mut types,
                op::TYPE_MATRIX,
                &[t, scalar, workgroup, rows, columns, purpose],
            );
            t
        };
        // One row for each token everywhere, except in the keys and values.
        let query = matrix(half, tokens, width, zero);
        let key = matrix(half, width, span, one);
        let scores = matrix(single, tokens, span, two);
        let half_scores = matrix(half, tokens, span, two);
        let weights = matrix(half, tokens, span, zero);
        let value = matrix(half, span, width, one);
        let sums = matrix(single, tokens, width, two);
        let half_sums = matrix(half, tokens, width, two);
        let ones_type = matrix(half, span, span, one);
        let [
            none,
            one_half,
            no_query,
            no_key,
            no_value,
            no_scores,
            no_sums,
            no_half_scores,
            no_half_sums,
            lowest,
            ones,
        ] = std::array::from_fn(|_| id());
        put(
            &mut types,
            op::CONSTANT,
            &[single, none, (-1e30f32).to_bits()],
        );
        put(&mut types, op::CONSTANT, &[half, one_half, 0x3c00]);
        for (t, zeros) in [
            (query, no_query),
            (key, no_key),
            (value, no_value),
            (scores, no_scores),
            (sums, no_sums),
            (half_scores, no_half_scores),
            (half_sums, no_half_sums),
        ] {
            put(&mut types, op::CONSTANT_NULL, &[t, zeros]);
        }
        put(&mut types, op::CONSTANT_COMPOSITE, &[scores, lowest, none]);
        put(
            &mut types,
            op::CONSTANT_COMPOSITE,
            &[ones_type, ones, one_half],
        );
        // How a matrix lies in a buffer, and a view that swaps rows and columns.
        let [layout, view, no] = std::array::from_fn(|_| id());
        let boolean = kind(op::TYPE_BOOL, &[]).unwrap_or_else(|_| {
            let t = id();
            put(&mut types, op::TYPE_BOOL, &[t]);
            t
        });
        put(&mut types, op::CONSTANT_FALSE, &[boolean, no]);
        put(&mut types, op::TYPE_LAYOUT, &[layout, two, zero]);
        put(&mut types, op::TYPE_VIEW, &[view, two, no, one, zero]);
        let [to_query, to_scores, to_sums, to_half, to_single] = std::array::from_fn(|_| id());
        const LOCAL: u32 = 7;
        const STORAGE: u32 = 12;
        put(&mut types, op::TYPE_POINTER, &[to_query, LOCAL, query]);
        put(&mut types, op::TYPE_POINTER, &[to_sums, LOCAL, sums]);
        put(&mut types, op::TYPE_POINTER, &[to_scores, LOCAL, scores]);
        put(&mut types, op::TYPE_POINTER, &[to_half, STORAGE, half]);
        put(&mut types, op::TYPE_POINTER, &[to_single, STORAGE, single]);
        // The queries, and for every token (all columns alike) the highest score and the sum of the
        // weights, and the weighted values.
        let [q, peak, sum, mixed] = std::array::from_fn(|_| id());

        let mut out = words[..5].to_vec();
        let (mut started, mut declared, mut in_main) = (false, false, false);
        for &(o, w) in &code {
            if o != op::CAPABILITY && !started {
                started = true;
                // CooperativeMatrixKHR and VulkanMemoryModel, which it needs. Then reductions,
                // conversions, operations per element, and loads and stores by layout (two).
                for c in [6022, 5345, 5430, 5431, 5432, 5433, 5439] {
                    put(&mut out, op::CAPABILITY, &[c]);
                }
                put(&mut out, op::EXTENSION, &text("SPV_KHR_cooperative_matrix"));
                put(&mut out, op::EXTENSION, &text("SPV_NV_cooperative_matrix2"));
                put(
                    &mut out,
                    op::EXTENSION,
                    &text("SPV_KHR_vulkan_memory_model"),
                );
                put(&mut out, op::EXTENSION, &text("SPV_NV_tensor_addressing"));
            }
            if o == op::MEMORY_MODEL {
                put(&mut out, o, &[0, 3]); // Logical, Vulkan
                continue;
            }
            if o == op::FUNCTION && !declared {
                declared = true;
                out.extend(&types);
            }
            // The calls of the placeholders give way to matrix instructions. In functions of their own
            // these would keep the sums in slow memory.
            let call = (o == op::FUNCTION_CALL).then(|| (w[2], &w[3..]));
            match call {
                Some((f, &[at, stride])) if f == start => {
                    let mut ins = |op: u32, t: u32, operands: &[u32]| {
                        instruction(&mut out, &mut id, op, t, operands)
                    };
                    let from = ins(op::ACCESS_CHAIN, to_half, &[queries, zero, at]);
                    let l = ins(op::CREATE_LAYOUT, layout, &[]);
                    let l = ins(op::LAYOUT_SIZE, layout, &[l, many, stride]);
                    let l = ins(op::LAYOUT_SLICE, layout, &[l, zero, tokens, zero, width]);
                    let loaded = ins(op::LOAD_TENSOR, query, &[from, no_query, l, 0, 0]);
                    put(&mut out, op::STORE, &[q, loaded]);
                    put(&mut out, op::STORE, &[peak, lowest]);
                    put(&mut out, op::STORE, &[sum, no_scores]);
                    put(&mut out, op::STORE, &[mixed, no_sums]);
                }
                Some((f, &[at, stride, token, position])) if f == walk => {
                    let mut ins = |op: u32, t: u32, operands: &[u32]| {
                        instruction(&mut out, &mut id, op, t, operands)
                    };
                    const ROW: u32 = 1; // Combine all columns of a row.
                    const VIEW: u32 = 1; // A view follows.

                    let l = ins(op::CREATE_LAYOUT, layout, &[]);
                    let l = ins(op::LAYOUT_SIZE, layout, &[l, many, stride]);
                    let place = ins(op::LAYOUT_SLICE, layout, &[l, zero, span, zero, width]);
                    let swapped = ins(op::CREATE_VIEW, view, &[]);
                    let from = ins(op::ACCESS_CHAIN, to_half, &[keys, zero, at]);
                    let k = ins(
                        op::LOAD_TENSOR,
                        key,
                        &[from, no_key, place, 0, VIEW, swapped],
                    );

                    let q = ins(op::LOAD, query, &[q]);
                    // GeForce cards multiply half floats much faster if the sums are half floats too.
                    // That is precise enough for one step; what adds up over steps has 32 bits.
                    let raw = ins(op::MULTIPLY_ADD, half_scores, &[q, k, no_half_scores]);
                    let raw = ins(op::FLOAT_CONVERT, scores, &[raw]);
                    let s = ins(op::PER_ELEMENT, scores, &[raw, score, token, position]);
                    let before = ins(op::LOAD, scores, &[peak]);
                    let here = ins(op::REDUCE, scores, &[s, ROW, highest]);
                    let now = ins(op::PER_ELEMENT, scores, &[before, raise, here]);
                    let w = ins(op::PER_ELEMENT, scores, &[s, weigh, now]);
                    let fade = ins(op::PER_ELEMENT, scores, &[before, decay, now]);
                    let w = ins(op::FLOAT_CONVERT, half_scores, &[w]);
                    let w = ins(op::CONVERT_USE, weights, &[w]);

                    // A product with ones adds up every row.
                    let old = ins(op::LOAD, scores, &[sum]);
                    let less = ins(op::MULTIPLY, scores, &[old, fade]);
                    let new = ins(op::MULTIPLY_ADD, half_scores, &[w, ones, no_half_scores]);
                    let new = ins(op::FLOAT_CONVERT, scores, &[new]);
                    let new = ins(op::ADD, scores, &[new, less]);
                    let old = ins(op::LOAD, sums, &[mixed]);
                    let fade = ins(op::REDUCE, sums, &[fade, ROW, first]);
                    let less = ins(op::MULTIPLY, sums, &[old, fade]);
                    // Not any earlier: until then, the registers have other uses.
                    let from = ins(op::ACCESS_CHAIN, to_half, &[values, zero, at]);
                    let v = ins(op::LOAD_TENSOR, value, &[from, no_value, place, 0, 0]);
                    let mix = ins(op::MULTIPLY_ADD, half_sums, &[w, v, no_half_sums]);
                    let mix = ins(op::FLOAT_CONVERT, sums, &[mix]);
                    let mix = ins(op::ADD, sums, &[mix, less]);
                    put(&mut out, op::STORE, &[peak, now]);
                    put(&mut out, op::STORE, &[sum, new]);
                    put(&mut out, op::STORE, &[mixed, mix]);
                }
                Some((f, &[at, stride])) if f == finish => {
                    let mut ins = |op: u32, t: u32, operands: &[u32]| {
                        instruction(&mut out, &mut id, op, t, operands)
                    };
                    let to = ins(op::ACCESS_CHAIN, to_single, &[parts, zero, at]);
                    let l = ins(op::CREATE_LAYOUT, layout, &[]);
                    let l = ins(op::LAYOUT_SIZE, layout, &[l, many, stride]);
                    let l = ins(op::LAYOUT_SLICE, layout, &[l, zero, tokens, zero, width]);
                    let all = ins(op::LOAD, sums, &[mixed]);
                    let top = ins(op::LOAD, scores, &[peak]);
                    let total = ins(op::LOAD, scores, &[sum]);
                    ins(op::PER_ELEMENT, scores, &[top, close, total, at]);
                    put(&mut out, op::STORE_TENSOR, &[to, all, l, 0, 0]);
                }
                _ => put(&mut out, o, w),
            }
            if o == op::FUNCTION {
                in_main = w[1] == main;
            }
            if o == op::LABEL && in_main {
                in_main = false;
                put(&mut out, op::VARIABLE, &[to_query, q, LOCAL]);
                put(&mut out, op::VARIABLE, &[to_scores, peak, LOCAL]);
                put(&mut out, op::VARIABLE, &[to_scores, sum, LOCAL]);
                put(&mut out, op::VARIABLE, &[to_sums, mixed, LOCAL]);
            }
        }
        out[3] = ids;
        Ok(out)
    }
}
