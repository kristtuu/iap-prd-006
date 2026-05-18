from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2 as cv


base_dir = Path(__file__).resolve().parent
images_dir = base_dir

images = {
    'portrets': images_dir / 'prd6_portret.jpg',
    'dzivnieks': images_dir / 'prd6_dzivnieks.jpg',
    'ainava': images_dir / 'prd6_ainava.jpg',
    'objekts': images_dir / 'prd6_objekts.jpg',
    'teksts': images_dir / 'prd6_teksts.jpg'
}

parameters = {
    'portrets': {
        'noise_type': 'mixed',
        'sigma': 15,
        'amount': 0.03,
        'median_ksize': 3,
        'gaussian_ksize': (3, 3),
        'canny_low': 50,
        'canny_high': 150,
        'dilation_size': 3,
        'dilation_iterations': 1
    },
    'dzivnieks': {
        'noise_type': 'mixed',
        'sigma': 20,
        'amount': 0.04,
        'median_ksize': 3,
        'gaussian_ksize': (5, 5),
        'canny_low': 60,
        'canny_high': 160,
        'dilation_size': 3,
        'dilation_iterations': 1
    },
    'ainava': {
        'noise_type': 'gaussian',
        'sigma': 25,
        'amount': 0.00,
        'median_ksize': 3,
        'gaussian_ksize': (5, 5),
        'canny_low': 50,
        'canny_high': 130,
        'dilation_size': 3,
        'dilation_iterations': 1
    },
    'objekts': {
        'noise_type': 'salt_pepper',
        'sigma': 0,
        'amount': 0.05,
        'median_ksize': 5,
        'gaussian_ksize': (3, 3),
        'canny_low': 70,
        'canny_high': 180,
        'dilation_size': 3,
        'dilation_iterations': 1
    },
    'teksts': {
        'noise_type': 'salt_pepper',
        'sigma': 0,
        'amount': 0.04,
        'median_ksize': 3,
        'gaussian_ksize': (3, 3),
        'canny_low': 80,
        'canny_high': 200,
        'dilation_size': 3,
        'dilation_iterations': 1
    }
}


def load_rgb(path):
    return np.array(Image.open(path).convert('RGB'))


def resize_if_large(img, max_side=900):
    image = Image.fromarray(img)
    width, height = image.size

    if max(width, height) <= max_side:
        return img

    scale = max_side / max(width, height)
    new_size = (int(width * scale), int(height * scale))
    image = image.resize(new_size, Image.Resampling.LANCZOS)

    return np.array(image)


def convert_to_grayscale(img):
    return cv.cvtColor(img, cv.COLOR_RGB2GRAY)


def add_gaussian_noise(img, sigma=25, random_seed=42):
    rng = np.random.default_rng(random_seed)

    noise = rng.normal(0, sigma, img.shape)
    noisy_image = img.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    return noisy_image


def add_salt_pepper_noise(img, amount=0.05, random_seed=42):
    rng = np.random.default_rng(random_seed)

    result = img.copy()
    augstums, platums = img.shape[:2]
    pixel_count = augstums * platums

    salt_count = int(pixel_count * amount / 2)
    pepper_count = int(pixel_count * amount / 2)

    salt_rows = rng.integers(0, augstums, salt_count)
    salt_cols = rng.integers(0, platums, salt_count)
    result[salt_rows, salt_cols] = 255

    pepper_rows = rng.integers(0, augstums, pepper_count)
    pepper_cols = rng.integers(0, platums, pepper_count)
    result[pepper_rows, pepper_cols] = 0

    return result


def add_noise(img, noise_type, sigma=25, amount=0.05, random_seed=42):
    if noise_type == 'gaussian':
        return add_gaussian_noise(img, sigma=sigma, random_seed=random_seed)

    if noise_type == 'salt_pepper':
        return add_salt_pepper_noise(img, amount=amount, random_seed=random_seed)

    if noise_type == 'mixed':
        noisy_image = add_gaussian_noise(img, sigma=sigma, random_seed=random_seed)
        noisy_image = add_salt_pepper_noise(
            noisy_image,
            amount=amount,
            random_seed=random_seed
        )
        return noisy_image

    return img.copy()


def create_edge_mask(img, canny_low, canny_high, dilation_size=3, dilation_iterations=1):
    grayscale_image = convert_to_grayscale(img)

    edges = cv.Canny(grayscale_image, canny_low, canny_high)

    kernel = np.ones((dilation_size, dilation_size), np.uint8)
    edge_mask = cv.dilate(edges, kernel, iterations=dilation_iterations)

    edge_mask = edge_mask > 0

    return edge_mask


def combined_noise_reduction(
    noisy_image,
    median_ksize=3,
    gaussian_ksize=(5, 5),
    canny_low=50,
    canny_high=150,
    dilation_size=3,
    dilation_iterations=1
):
    median_result = cv.medianBlur(noisy_image, median_ksize)

    gaussian_result = cv.GaussianBlur(
        median_result,
        gaussian_ksize,
        sigmaX=0
    )

    edge_mask = create_edge_mask(
        median_result,
        canny_low,
        canny_high,
        dilation_size,
        dilation_iterations
    )

    combined_result = gaussian_result.copy()
    combined_result[edge_mask] = median_result[edge_mask]

    return median_result, gaussian_result, edge_mask, combined_result


def show_results(
    title,
    original_image,
    noisy_image,
    median_result,
    gaussian_result,
    edge_mask,
    combined_result
):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Oriģinālais attēls')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(noisy_image)
    axes[0, 1].set_title('Trokšņainais attēls')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(median_result)
    axes[0, 2].set_title('Mediānas filtrs')
    axes[0, 2].axis('off')

    axes[1, 0].imshow(gaussian_result)
    axes[1, 0].set_title('Gaussa filtrs')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(edge_mask, cmap='gray')
    axes[1, 1].set_title('Malu maska')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(combined_result)
    axes[1, 2].set_title('Kombinētais rezultāts')
    axes[1, 2].axis('off')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def print_parameters(image_name, params):
    print(f'\n{image_name}')
    print(f"Troksnis: {params['noise_type']}")
    print(f"Gaussa trokšņa sigma: {params['sigma']}")
    print(f"Sāls un piparu trokšņa daudzums: {params['amount']}")
    print(f"Mediānas filtrs: {params['median_ksize']}")
    print(f"Gaussa filtrs: {params['gaussian_ksize']}")
    print(f"Canny sliekšņi: {params['canny_low']} un {params['canny_high']}")
    print(f"Dilācijas kodols: {params['dilation_size']}x{params['dilation_size']}")
    print(f"Dilācijas iterācijas: {params['dilation_iterations']}")


for image_name, path in images.items():
    if not path.exists():
        print(f'[!] Nav atrasts fails: {path}')
        continue

    original_image = load_rgb(path)
    original_image = resize_if_large(original_image)

    params = parameters[image_name]

    noisy_image = add_noise(
        original_image,
        noise_type=params['noise_type'],
        sigma=params['sigma'],
        amount=params['amount'],
        random_seed=42
    )

    median_result, gaussian_result, edge_mask, combined_result = combined_noise_reduction(
        noisy_image,
        median_ksize=params['median_ksize'],
        gaussian_ksize=params['gaussian_ksize'],
        canny_low=params['canny_low'],
        canny_high=params['canny_high'],
        dilation_size=params['dilation_size'],
        dilation_iterations=params['dilation_iterations']
    )

    print_parameters(image_name, params)

    show_results(
        image_name,
        original_image,
        noisy_image,
        median_result,
        gaussian_result,
        edge_mask,
        combined_result
    )