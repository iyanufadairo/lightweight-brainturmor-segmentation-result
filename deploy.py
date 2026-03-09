import os
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# Load the trained model
my_model = load_model(r"C:\Users\HP\Desktop\BT Segmentation\saved_model\3D_unet_100_epochs_2_batch_patch_training.keras")

# Function to preprocess a new NIfTI file
def preprocess_nifti(file_path, patch_size=(96, 96, 96)):
    # Load the NIfTI file
    image = nib.load(file_path).get_fdata()
    
    # Normalize the image (fix: flatten fully, then reshape back)
    scaler = MinMaxScaler()
    image = scaler.fit_transform(image.reshape(-1, 1)).reshape(image.shape)
    
    # Pad or crop the image to match the patch size
    if image.shape != patch_size:
        start_x = (image.shape[0] - patch_size[0]) // 2
        start_y = (image.shape[1] - patch_size[1]) // 2
        start_z = (image.shape[2] - patch_size[2]) // 2
        image = image[
            start_x:start_x + patch_size[0],
            start_y:start_y + patch_size[1],
            start_z:start_z + patch_size[2]
        ]
    
    # Expand dimensions for model input (batch + channel)
    image = np.expand_dims(image, axis=0)
    image = np.expand_dims(image, axis=-1)
    return image

# Function to run segmentation and save results
def run_segmentation(model, input_file, output_folder):
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Preprocess the input file
    input_image = preprocess_nifti(input_file)
    
    # Run segmentation
    prediction = model.predict(input_image)
    prediction_argmax = np.argmax(prediction, axis=4)[0, :, :, :]
    
    # Save the segmentation result
    output_file = os.path.join(
        output_folder,
        os.path.basename(input_file).replace('.nii.gz', '_segmentation.nii.gz')
    )
    nib.save(nib.Nifti1Image(prediction_argmax.astype(np.float32), np.eye(4)), output_file)
    print(f"Segmentation saved to {output_file}")

# Example usage — update these paths
input_file = r"C:\Users\HP\Downloads\3D_unet_100_epochs_2_batch_patch_training.keras.nii.gz"
output_folder = r"C:\Users\HP\Desktop\BT Segmentation\output_folder"
run_segmentation(my_model, input_file, output_folder)
