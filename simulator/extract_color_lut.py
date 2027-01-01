import cv2, numpy as np, glob, os

def generate_lut(real_images_folder, output_lut="color_lut.npy"):
    # Get the absolute path of the folder to prevent path errors
    folder_path = os.path.abspath(real_images_folder)
    print(f"Looking for images in: {folder_path}")
    
    paths = glob.glob(os.path.join(folder_path, "*.png")) + glob.glob(os.path.join(folder_path, "*.jpg")) + glob.glob(os.path.join(folder_path, "*.jpeg"))
    
    if not paths:
        print(f"❌ ERROR: No images found in {folder_path}")
        print("Please make sure you created the 'real_samples' folder and put your .png or .jpg images inside it.")
        return
        
    print(f"✅ Found {len(paths)} images. Extracting color profile...")

    r_sum = np.zeros(256); g_sum = np.zeros(256); b_sum = np.zeros(256); count = np.zeros(256)
        
    for path in paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR) # BGR
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Only consider pupil pixels (ignore pure black background)
        mask = gray > 8 
        vals = gray[mask]
        b = img[:,:,0][mask]
        g = img[:,:,1][mask]
        r = img[:,:,2][mask]
        
        for i in range(256):
            idx = (vals == i)
            if np.any(idx):
                r_sum[i] += np.sum(r[idx])
                g_sum[i] += np.sum(g[idx])
                b_sum[i] += np.sum(b[idx])
                count[i] += np.sum(idx)
                
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        if count[i] > 0:
            # Calculate mean B, G, R for this specific gray intensity
            lut[i, 0] = [b_sum[i]/count[i], g_sum[i]/count[i], r_sum[i]/count[i]]
        else:
            lut[i, 0] = [i, i, i] # Fallback to grayscale
            
    # Save the LUT next to the script
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_lut)
    np.save(out_path, lut)
    print(f"✅ Color LUT saved to {out_path}")

if __name__ == "__main__":
    # We use __file__ to ensure it always looks next to the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    real_folder = os.path.join(script_dir, "real_samples")
    generate_lut(real_folder, "color_lut.npy")