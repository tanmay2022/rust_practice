
use ocl::{Buffer, Context, Device, Kernel, Platform, Program, Queue};

fn main() -> ocl::Result<()> {

    // Select OpenCL platform and device
    let platform = Platform::default();
    let device = Device::first(platform)?;

    // Create OpenCL context
    let context = Context::builder()
        .platform(platform)
        .devices(device)
        .build()?;

    // Create command queue
    let queue = Queue::new(
        &context,
        device,
        None
    )?;

    // OpenCL kernel source
    let kernel_source = r#"
        __kernel void vector_add(
            __global const float* a,
            __global const float* b,
            __global float* c
        )
        {
            int gid = get_global_id(0);
            c[gid] = a[gid] + b[gid];
        }
    "#;

    // Compile OpenCL program
    let program = Program::builder()
        .src(kernel_source)
        .devices(device)
        .build(&context)?;

    // Input data
    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![10.0f32, 20.0, 30.0, 40.0];

    let n = a.len();

    // Create GPU buffers
    let buffer_a = Buffer::<f32>::builder()
        .queue(queue.clone())
        .len(n)
        .copy_host_slice(&a)
        .build()?;

    let buffer_b = Buffer::<f32>::builder()
        .queue(queue.clone())
        .len(n)
        .copy_host_slice(&b)
        .build()?;

    let buffer_c = Buffer::<f32>::builder()
        .queue(queue.clone())
        .len(n)
        .build()?;

    // Create OpenCL kernel
    let kernel = Kernel::builder()
        .program(&program)
        .name("vector_add")
        .queue(queue.clone())
        .global_work_size(n)
        .arg(&buffer_a)
        .arg(&buffer_b)
        .arg(&buffer_c)
        .build()?;

    // Execute kernel
    unsafe {
        kernel.cmd().enq()?;
    }

    // Read GPU results
    let mut result = vec![0.0f32; n];

    buffer_c.read(&mut result).enq()?;

    queue.finish()?;

    println!("Result: {:?}", result);

    Ok(())
}

