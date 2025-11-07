use criterion::{criterion_group, criterion_main, Criterion};
use kimi_cpu_infer::main;  // Adjust to your entry fn

fn inference_bench(c: &mut Criterion) {
    c.bench_function("kimi_forward_512tokens", |b| {
        b.iter(|| {
            // Mock prompt, run forward pass
            let prompt = "You are Kimi...".to_string();
            // Call your inference logic here
        });
    });
}

criterion_group!(benches, inference_bench);
criterion_main!(benches);c