use ndarray::{Array2, Array3, s};

/// Performs a 2D convolution operation on input images with configurable stride and padding.
///
/// # Arguments
/// * `input_image` - Input image as 3D array (channels, height, width)
/// * `kernel` - Convolution kernel as 3D array (channels, height, width)
/// * `stride` - Step size for the sliding window
/// * `padding` - Zero-padding to add around the input
///
/// # Returns
/// A 2D array containing the convolution output
fn conv2d(
    input_image: &Array3<f32>,
    kernel: &Array3<f32>,
    stride: usize,
    padding: usize,
) -> Array2<f32> {
    let (channels, input_height, input_width) = input_image.dim();
    let (_, kernel_height, kernel_width) = kernel.dim();

    // Apply padding to input if needed
    let input_padded = if padding > 0 {
        let mut padded = Array3::<f32>::zeros((
            channels,
            input_height + 2 * padding,
            input_width + 2 * padding,
        ));
        padded
            .slice_mut(s![.., padding..padding + input_height, padding..padding + input_width])
            .assign(input_image);
        padded
    } else {
        input_image.clone()
    };

    // Calculate output dimensions
    let output_height = (input_padded.dim().1 - kernel_height) / stride + 1;
    let output_width = (input_padded.dim().2 - kernel_width) / stride + 1;

    let mut output = Array2::<f32>::zeros((output_height, output_width));

    // Perform convolution operation
    for i in 0..output_height {
        for j in 0..output_width {
            let h_start = i * stride;
            let w_start = j * stride;

            // Extract the current window
            let window = input_padded.slice(s![
                ..,
                h_start..h_start + kernel_height,
                w_start..w_start + kernel_width
            ]);

            // Element-wise multiplication and summation across all channels
            let result = (&window * kernel).sum();
            output[[i, j]] = result;
        }
    }

    output
}

fn main() {
    println!("============================================================");
    println!("2D Convolution Algorithm Demo");
    println!("============================================================");

    // Test 1: Basic 5x5 input with 3x3 edge detection kernel
    let input = Array3::from_shape_vec(
        (1, 5, 5),
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0,
            2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0,
        ],
    )
    .unwrap();

    let edge_kernel = Array3::from_shape_vec(
        (1, 3, 3),
        vec![-1.0, -1.0, -1.0, -1.0, 8.0, -1.0, -1.0, -1.0, -1.0],
    )
    .unwrap();

    println!("\nTest 1: stride=1, padding=0 (Edge Detection)");
    println!("Input shape: {:?}", input.dim());
    let output1 = conv2d(&input, &edge_kernel, 1, 0);
    println!("Output shape: {:?}", output1.dim());
    println!("Output:\n{:.1}", output1);

    // Test 2: With padding
    println!("\n============================================================");
    println!("Test 2: stride=1, padding=1 (Edge Detection with Padding)");
    println!("============================================================");
    let output2 = conv2d(&input, &edge_kernel, 1, 1);
    println!("Output shape: {:?}", output2.dim());
    println!("Output:\n{:.1}", output2);

    // Test 3: With stride=2
    println!("\n============================================================");
    println!("Test 3: stride=2, padding=0 (Edge Detection with Stride)");
    println!("============================================================");
    let output3 = conv2d(&input, &edge_kernel, 2, 0);
    println!("Output shape: {:?}", output3.dim());
    println!("Output:\n{:.1}", output3);

    // Test 4: Blur kernel
    println!("\n============================================================");
    println!("Test 4: Average Blur Kernel (3x3)");
    println!("============================================================");
    let blur_kernel = Array3::from_shape_vec(
        (1, 3, 3),
        vec![
            1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
            1.0 / 9.0, 1.0 / 9.0,
        ],
    )
    .unwrap();
    let output4 = conv2d(&input, &blur_kernel, 1, 0);
    println!("Output shape: {:?}", output4.dim());
    println!("Output:\n{:.1}", output4);

    // Test 5: Multi-channel RGB image
    println!("\n============================================================");
    println!("Test 5: Multi-channel RGB Image (3x4x4)");
    println!("============================================================");
    let rgb_input = Array3::from_shape_vec(
        (3, 4, 4),
        vec![
            // R channel
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, // G channel
            16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0,
            1.0, // B channel
            1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
        ],
    )
    .unwrap();

    let rgb_kernel = Array3::from_shape_vec(
        (3, 3, 3),
        vec![
            // R channel kernel (vertical edge detection)
            1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0,
            // G channel kernel
            1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0,
            // B channel kernel
            1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, 1.0 / 3.0, 0.0, -1.0 / 3.0,
        ],
    )
    .unwrap();

    let output5 = conv2d(&rgb_input, &rgb_kernel, 1, 0);
    println!("Output shape: {:?}", output5.dim());
    println!("Output:\n{:.1}", output5);

    println!("\n============================================================");
    println!("Demo Complete!");
    println!("============================================================");
}