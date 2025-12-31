import pandas as pd
import numpy as np
import os
import nibabel as nib
import imageio
from tqdm import tqdm

def finalize_dataset_preparation(manifest_file, diagnostics_file, source_directory, output_directory, slice_index=100):

    print("--- Starting Final Dataset Organization and 2D Slice Extraction (Multi-View, Canonical) ---")

    print("\n[Step 1] Loading and merging metadata files...")
    try:
        manifest_df = pd.read_csv(manifest_file)
        diagnostics_df = pd.read_csv(diagnostics_file)
    except FileNotFoundError as e:
        print(f"Error: A required CSV file was not found. {e}")
        return

    manifest_df['merge_key'] = manifest_df['Subject'].astype(str) + "_" + manifest_df['Visit'].astype(str)
    diagnostics_df['merge_key'] = diagnostics_df['PTID'].astype(str) + "_" + diagnostics_df['VISCODE'].astype(str)

    diag_subset = diagnostics_df[['merge_key', 'DIAGNOSIS', 'VISCODE2']]

    master_df = pd.merge(manifest_df, diag_subset, on='merge_key', how='left')
    master_df.dropna(subset=['DIAGNOSIS'], inplace=True)
    master_df['DIAGNOSIS'] = master_df['DIAGNOSIS'].astype(int)

    print(f" - Successfully created a master list for {len(master_df)} scans.")

    print(f"\n[Step 2] Finding 3D scans in '{source_directory}' and extracting slices at index {slice_index}...")

    if not os.path.isdir(source_directory):
        print(f"Error: Could not find the source folder '{source_directory}'. Please check the path.")
        return

    processed_rows = []

    for index, row in tqdm(master_df.iterrows(), total=master_df.shape[0], desc="Processing scans"):
        subject_id = row['Subject']
        visit_label = row['VISCODE2']
        image_id = str(row['Image Data ID'])

        source_path = None
        for root, dirs, files in os.walk(source_directory):
            if image_id in root:
                for file in files:
                    if file.endswith((".nii", ".nii.gz")):
                        source_path = os.path.join(root, file)
                        break
            if source_path:
                break

        if source_path and os.path.exists(source_path):
            try:
                nifti_image = nib.load(source_path)
                nifti_image = nib.as_closest_canonical(nifti_image)
                image_data_3d = nifti_image.get_fdata()
                X, Y, Z = image_data_3d.shape

                axial_slice = image_data_3d[:, :, min(slice_index, Z - 1)]
                coronal_slice = image_data_3d[:, min(slice_index, Y - 1), :]
                sagittal_slice = image_data_3d[min(slice_index, X - 1), :, :]

                def normalize(img):
                    return (255.0 * (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-5)).astype(np.uint8)

                axial_slice = normalize(axial_slice)
                coronal_slice = normalize(coronal_slice)
                sagittal_slice = normalize(sagittal_slice)

                final_dataset_folder = os.path.join(output_directory, "final_dataset_multiview")
                patient_folder = os.path.join(final_dataset_folder, subject_id)
                visit_folder = os.path.join(patient_folder, visit_label)
                os.makedirs(visit_folder, exist_ok=True)

                imageio.imwrite(os.path.join(visit_folder, "axial.png"), np.rot90(axial_slice))
                imageio.imwrite(os.path.join(visit_folder, "coronal.png"), np.rot90(coronal_slice))
                imageio.imwrite(os.path.join(visit_folder, "sagittal.png"), np.rot90(sagittal_slice))

                processed_rows.append(row)

            except Exception as e:
                print(f" - Warning: Could not process file for Image ID {image_id}. Error: {e}")

    print(f"\n--- Organization and Preprocessing Complete ---")
    print(f"✅ Successfully created {len(processed_rows) * 3} 2D slice images (3 per visit, canonical orientation).")

    final_metadata_df = pd.DataFrame(processed_rows)
    final_dataset_folder = os.path.join(output_directory, "final_dataset_multiview")
    os.makedirs(final_dataset_folder, exist_ok=True)

    output_metadata_path = os.path.join(final_dataset_folder, 'master_metadata.csv')
    final_metadata_df.to_csv(output_metadata_path, index=False)

    print(f"\n✅ A final master metadata file has been created at: '{output_metadata_path}'")
    print("Each visit now contains axial.png, coronal.png, sagittal.png (canonical orientation).")

if __name__ == "__main__":
    manifest_filename = r"C:\Users\Akshant Verma\Alzheimer's thesis\data\299_participants_download_manifest.csv"
    diagnostics_filename = r"C:\Users\Akshant Verma\Alzheimer's thesis\data\299_participants_cohort.csv"
    unzipped_data_folder = r"C:\Users\Akshant Verma\Alzheimer's thesis\data\299_download"
    output_folder = "."

    finalize_dataset_preparation(
        manifest_filename,
        diagnostics_filename,
        unzipped_data_folder,
        output_folder,
        slice_index=100
    )
