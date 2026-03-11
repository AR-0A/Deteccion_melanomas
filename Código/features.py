import cv2
import numpy as np
from scipy.stats import entropy
import os

def preprocess_hair_removal(img_rgb):
    """
    Applies morphological closing to remove hair/artifacts.
    """
    # Convert to grayscale for morphological operations structure
    # But we want to apply it on RGB. 
    # A simple approach for dermoscopy is closing on grayscale then reconstructing, 
    # or just closing on each channel.
    # Here we use a standard method: Convert to grayscale, apply blackhat to find hairs, inpaint.
    # OR simpler: Median blur / Morphological Closing.
    
    # Method 1: Morphological BlackHat for hair detection + Inpainting (Too slow for on-the-fly?)
    # Method 2: Simple Closing (Fast)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    # Perform closing on each channel or convert to Lab
    # For speed and "reasonableness", we use simple median blur or closing
    # heavily blurring can destroy texture. 
    # Let's use the Blackhat inpainting method which is standard in papers but maybe slow.
    # Let's stick to a strong median blur or bilateral filter if we want speed.
    # User asked: "difuminar un poco la imagen en los casos que no es claro"
    
    # Effective simple hair removal:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    
    # Thresholding to create hair mask
    _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    
    # Inpaint
    inpainted = cv2.inpaint(img_rgb, thresh, 1, cv2.INPAINT_TELEA)
    
    return inpainted

def get_lesion_mask(img_rgb):
    """
    Generates a binary mask of the lesion using Otsu's thresholding on Saturation/Blue channel
    or simple gray.
    """
    # Convert to Gray
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    
    # Otsu's thresholding
    # Usually lesions are darker than skin. 
    # Inverse thresholding might be needed.
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morphological opening to remove small noise
    kernel = np.ones((5,5),np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Keep only largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        mask_clean = np.zeros_like(mask)
        cv2.drawContours(mask_clean, [c], -1, 255, -1)
        return mask_clean
    return mask

def calculate_asymmetry(mask):
    """
    Calculates asymmetry index.
    Index = (Area of non-overlap / Area of lesion) for both axes.
    """
    if np.sum(mask) == 0:
        return 0.0, 0.0
        
    # Find centroid / bounding box to center the mask
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return 0.0, 0.0
    
    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])
    
    # Shift mask to center
    rows, cols = mask.shape
    shift_x = cols//2 - cX
    shift_y = rows//2 - cY
    
    M_mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    centered = cv2.warpAffine(mask, M_mat, (cols, rows))
    
    # Flip Horizontal
    flip_h = cv2.flip(centered, 1)
    # Flip Vertical
    flip_v = cv2.flip(centered, 0)
    
    # Calculate differences (XOR)
    diff_h = cv2.bitwise_xor(centered, flip_h)
    diff_v = cv2.bitwise_xor(centered, flip_v)
    
    area_total = np.sum(centered) / 255.0
    
    if area_total == 0: return 0.0, 0.0
    
    score_h = (np.sum(diff_h) / 255.0) / area_total
    score_v = (np.sum(diff_v) / 255.0) / area_total
    
    return score_h, score_v

def calculate_color_features(img_rgb, mask):
    """
    Extracts color variability and histogram features.
    """
    # Mask the image
    masked_img = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
    
    # We only care about pixels inside the mask
    # Flatten pixels
    pixels = img_rgb[mask == 255]
    
    if len(pixels) == 0:
        # Return zeros if no lesion found
        return np.zeros(15) # 3 std + 3 entropy + 9 hist (3x3 bins)
    
    # 1. Variability (Std Dev per channel)
    std_r = np.std(pixels[:, 0])
    std_g = np.std(pixels[:, 1])
    std_b = np.std(pixels[:, 2])
    
    # 2. Entropy per channel (measure of randomness)
    def calc_entropy(channel_pixels):
        hist, _ = np.histogram(channel_pixels, bins=256, range=(0,256))
        prob = hist / np.sum(hist)
        return entropy(prob, base=2)
        
    ent_r = calc_entropy(pixels[:, 0])
    ent_g = calc_entropy(pixels[:, 1])
    ent_b = calc_entropy(pixels[:, 2])
    
    # 3. Color Histograms (3 bins per channel for compactness -> low dimension)
    # Or maybe 5 bins. Let's do 3 bins to keep MLP small: Low, Mid, High intensity.
    hist_r, _ = np.histogram(pixels[:, 0], bins=3, range=(0,256), density=True)
    hist_g, _ = np.histogram(pixels[:, 1], bins=3, range=(0,256), density=True)
    hist_b, _ = np.histogram(pixels[:, 2], bins=3, range=(0,256), density=True)
    
    features = np.array([
        std_r, std_g, std_b,
        ent_r, ent_g, ent_b,
        *hist_r, *hist_g, *hist_b
    ])
    
    # Normalize features roughly to 0-1 range? 
    # Std can be up to ~128. Entropy up to 8. Hist is 0-1.
    # We will normalize in the dataset or model, but let's normalize roughly here.
    features[0:3] /= 128.0 
    features[3:6] /= 8.0
    
    return features

def extract_features(img_np):
    """
    Main entry point.
    img_np: numpy array (H, W, 3) RGB 0-255
    """
    # 1. Hair Removal
    clean_img = preprocess_hair_removal(img_np)
    
    # 2. Segmentation
    mask = get_lesion_mask(clean_img)
    
    # 3. Asymmetry
    asym_h, asym_v = calculate_asymmetry(mask)
    
    # 4. Color
    color_feats = calculate_color_features(clean_img, mask)
    
    # Combine
    # Vector size: 2 (asym) + 15 (color) = 17 features
    return np.concatenate(([asym_h, asym_v], color_feats)).astype(np.float32)

if __name__ == "__main__":
    # Simple test
    # Create a dummy image
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    cv2.circle(dummy, (112, 112), 50, (100, 50, 50), -1) # Brown circle
    # Add some noise/hair
    cv2.line(dummy, (50,50), (150,150), (0,0,0), 2)
    
    feats = extract_features(dummy)
    print("Feature vector shape:", feats.shape)
    print("Features:", feats)
