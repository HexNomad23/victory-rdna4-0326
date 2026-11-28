//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::core::s;

use crate::object::This;

/// Compute pass that sanitizes the HDR color input before PC FidelityFX
/// (FSR 4.1.2 FP8 ML upscaler): replaces NaN/Inf with the finite 8-neighbor
/// mean and clamps negative FP16 values to 0.
const SANITIZE_HDR_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))"
cbuffer Rect : register(b0) { uint rw; uint rh; };
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void sanitize(uint3 id : SV_DispatchThreadID) {
    if (id.x >= rw || id.y >= rh) return;
    float4 c = src.Load(int3(id.xy, 0));
    bool bad = any(isnan(c.rgb)) || any(isinf(c.rgb));
    float3 rgb = bad ? 0.0 : clamp(c.rgb, 0.0, 65000.0);
    if (bad) {
        float3 acc = 0.0;
        float cnt = 0.0;
        [unroll] for (int dy = -1; dy <= 1; dy++) {
            [unroll] for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int2 np = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), int2(int(rw) - 1, int(rh) - 1));
                float3 n = src.Load(int3(np, 0)).rgb;
                if (!any(isnan(n)) && !any(isinf(n))) {
                    acc += clamp(n, 0.0, 65000.0);
                    cnt += 1.0;
                }
            }
        }
        rgb = cnt > 0.0 ? (acc / cnt) : 0.0;
    }
    float a = (isnan(c.a) || isinf(c.a)) ? 1.0 : saturate(c.a);
    dst[id.xy] = float4(rgb, a);
}
"#;

struct HdrSlot {
    width: u64,
    height: u32,
    format: i32,
    state: D3D12_RESOURCE_STATES,
    texture: ID3D12Resource,
    heap: ID3D12DescriptorHeap,
}

// SAFETY: D3D12 resources and descriptor heaps are free-threaded.
unsafe impl Send for HdrSlot {}

struct SanitizePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    step: usize,
    ring: Mutex<(usize, [Option<HdrSlot>; 8])>,
}

// SAFETY: D3D12 pipeline state and root signature are immutable and free-threaded.
unsafe impl Send for SanitizePass {}
// SAFETY: as above; `ring` is mutex-guarded.
unsafe impl Sync for SanitizePass {}

fn sanitize_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FSR_SANITIZE").is_none_or(|v| v != "0"))
}

fn sanitize_pass() -> Option<&'static SanitizePass> {
    static PASS: OnceLock<Option<SanitizePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = crate::host::host()?;
        let code = crate::host::compile(SANITIZE_HDR_SOURCE, s!("sanitize"), s!("cs_5_1"))
            .inspect_err(|e| tracing::warn!(error = %e, "HDR sanitizer shader failed to compile"))
            .ok()?;
        // SAFETY: self-contained root signature in bytecode; standard device creation.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            let pso = host.device.CreateComputePipelineState(&desc);
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            let pso = pso.ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            Some(SanitizePass {
                root,
                pso,
                step,
                ring: Mutex::new((0, std::array::from_fn(|_| None))),
            })
        }
    })
    .as_ref()
}

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// The active host list for one synchronous external recording call.
pub struct Recording<'a>(&'a crate::host::HostList);

impl Recording<'_> {
    /// Move a title texture to the state the provider will see. The list
    /// holds the backing resource through submission.
    pub fn texture(&self, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?.clone();
        crate::list::ensure_state(self.0, resource, state);
        let state = crate::host::legal_state(&texture, state);
        Some((texture, state))
    }

    /// Prepare aliases, mip uploads and depth twins like a compute SRV.
    pub fn prepare_input(&self, resource: This) -> Option<()> {
        let texture = crate::resource::host_resource(resource)?;
        let aliased = crate::resource::alias_of(resource)
            .is_some_and(|source| crate::texture::alias(self.0, resource, source));
        if !aliased && crate::texture::title_written(texture) {
            crate::texture::upload_from(self.0, resource, 0);
        }
        self.0.twin_use(resource, false, false);
        Some(())
    }

    /// Produces a sanitized copy of an HDR input color texture (`R16G16B16A16_FLOAT`
    /// or `R11G11B10_FLOAT`) in `wanted_state` over `[0..render_size[0], 0..render_size[1])`,
    /// removing NaN/Inf, negative FP16 values, and isolated dark-surface fireflies
    /// before PC FSR 4.1.2 upscaling. Returns `None` if disabled or unsupported.
    pub fn sanitize_hdr(
        &self,
        src: &ID3D12Resource,
        render_size: [u32; 2],
        wanted_state: u32,
    ) -> Option<ID3D12Resource> {
        const READ_ONLY_MASK: u32 = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_COPY_SOURCE.0) as u32;
        if !sanitize_on()
            || render_size[0] == 0
            || render_size[1] == 0
            || (wanted_state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32) == 0
            || (wanted_state & !READ_ONLY_MASK) != 0
        {
            return None;
        }
        let host = crate::host::host()?;
        let pass = sanitize_pass()?;
        // SAFETY: `src` is a live D3D12 texture.
        let desc = unsafe { src.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || (desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT && desc.Format != DXGI_FORMAT_R11G11B10_FLOAT)
        {
            return None;
        }
        let wanted = D3D12_RESOURCE_STATES(wanted_state as i32);
        // Track each ring slot's exact D3D12 state: explicitly transitioned
        // `Texture2D` resources (`COMMON -> UAV -> wanted`) do NOT decay back
        // to `COMMON` at `ExecuteCommandLists` boundaries without
        // `ALLOW_SIMULTANEOUS_ACCESS`.
        let (dst, heap, before) = {
            let mut guard = pass.ring.lock().unwrap_or_else(|e| e.into_inner());
            let idx = guard.0 % guard.1.len();
            guard.0 = guard.0.wrapping_add(1);
            let slot = &mut guard.1[idx];
            let needs_new = slot.as_ref().is_none_or(|s| {
                s.width != desc.Width || s.height != desc.Height || s.format != desc.Format.0
            });
            if needs_new {
                let mut dst_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Alignment: 0,
                    Width: desc.Width,
                    Height: desc.Height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                };
                let heap_props = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let mut tex: Option<ID3D12Resource> = None;
                // SAFETY: valid default-heap texture and shader-visible heap creations.
                let heap: ID3D12DescriptorHeap = unsafe {
                    host.device
                        .CreateCommittedResource(
                            &heap_props,
                            D3D12_HEAP_FLAG_NONE,
                            &mut dst_desc,
                            D3D12_RESOURCE_STATE_COMMON,
                            None,
                            &mut tex,
                        )
                        .ok()?;
                    host.device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 2,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?
                };
                let texture = tex?;
                crate::host::name(&texture, || "fsr hdr sanitized".into());
                *slot = Some(HdrSlot {
                    width: desc.Width,
                    height: desc.Height,
                    format: desc.Format.0,
                    state: D3D12_RESOURCE_STATE_COMMON,
                    texture,
                    heap,
                });
            }
            let s = slot.as_mut()?;
            let before = s.state;
            s.state = wanted;
            (s.texture.clone(), s.heap.clone(), before)
        };
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                format = desc.Format.0,
                width = desc.Width,
                height = desc.Height,
                render = ?render_size,
                "FidelityFX: HDR input sanitizer active (VICTORY_FSR_SANITIZE)"
            );
        });
        self.0.keep(src);
        self.0.keep(&dst);
        self.0.keep(&heap);
        let list = self.commands();
        // SAFETY: live D3D12 device, resources, 2-slot shader-visible heap, and open list.
        unsafe {
            let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + pass.step };
            let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
            let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + pass.step as u64 };
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: desc.Format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: desc.Format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            };
            host.device.CreateShaderResourceView(src, Some(&srv), cpu0);
            host.device.CreateUnorderedAccessView(&dst, None, Some(&uav), cpu1);
            if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let b = crate::host::transition(&dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                list.ResourceBarrier(&[b]);
            }
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRoot32BitConstants(0, 2, render_size.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu0);
            list.SetComputeRootDescriptorTable(2, gpu1);
            list.Dispatch(render_size[0].div_ceil(8), render_size[1].div_ceil(8), 1);
            let b = crate::host::transition(&dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, wanted);
            list.ResourceBarrier(&[b]);
        }
        Some(dst)
    }

    /// Access flushes any pending host barriers before the provider runs.
    pub fn commands(&self) -> &ID3D12GraphicsCommandList {
        &self.0.list
    }
}

/// The producer recorded its output on the host's command list.
pub fn output_written(resource: This) {
    crate::texture::host_written(resource);
}

/// Settle submitted title work before releasing a provider's private GPU resources.
pub fn finish_submitted() {
    crate::queue::before_sync();
    crate::host::settle_for_fence();
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(list: This, f: impl FnOnce(&Recording<'_>) -> R) -> Option<R> {
    let list = crate::list::thin::for_external(list)?;
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&Recording(host)));
        state.external_compute();
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_pass_builds() {
        if crate::host::host().is_none() {
            return;
        }
        assert!(sanitize_pass().is_some(), "HDR sanitizer compute pass must compile and create PSO");
    }
}
