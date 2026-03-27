import os
import shutil
from tqdm import tqdm

import nibabel as nib


# paths to downloaded and unzipped IXI data
t1_data_path = '/home/tai/Downloads/IXI-T1/'  # path to IXI datasets downloaded from https://brain-development.org/ixi-dataset/
t2_data_path = '/home/tai/Downloads/IXI-T2/'  # path to IXI datasets downloaded from https://brain-development.org/ixi-dataset/

# just a tmp folder that will be deleted
tmp_path = 'tmp'  # '/path/to/tmp'
# output path to preprocessed files
final_path = '/home/tai/Documents/path/to/IXI'
final_t1_path = os.path.join(final_path, 't1')
final_t2_path = os.path.join(final_path, 't2')

# path where captk is installed
path_to_captk = '/home/tai/Documents/Software/CaPTk/1.9.0'

os.makedirs(tmp_path, exist_ok=True)
os.makedirs(final_t1_path, exist_ok=True)
os.makedirs(final_t2_path, exist_ok=True)

for i, image_name in tqdm(enumerate(sorted(os.listdir(t1_data_path))[0:])):

    uid = image_name.split('-T1.nii.gz')[0]
    t1_image_file = os.path.join(t1_data_path, image_name)
    t2_image_file = os.path.join(t2_data_path, uid + '-T2.nii.gz')

    if not os.path.exists(t2_image_file):
        print(f'{t2_image_file} does not exist')
        continue

    command = f'{os.path.join(path_to_captk, "captk")} {os.path.join(path_to_captk, "BraTSPipeline.cwl")} -t1 {t1_image_file} -t1c {t1_image_file} -t2 {t2_image_file} -fl {t2_image_file} -o {tmp_path} -b 0 -p {uid} -i 0 -s 0 -d 0'

    code_exit = os.system(command)
    if code_exit != 0:
        print(code_exit)

    t1_tmp_path = os.path.join(tmp_path, f'T1_to_SRI.nii.gz')
    t2_tmp_path = os.path.join(tmp_path, f'T2_to_SRI.nii.gz')
    t1 = nib.load(t1_tmp_path).get_fdata()
    t2 = nib.load(t2_tmp_path).get_fdata()
    print(f'\n\n{uid}: {t1.min()}, {t1.max()}, {t2.min()}, {t2.max()}\n\n')

    os.rename(t1_tmp_path, os.path.join(final_t1_path, f'{uid}_t1_to_SRI.nii.gz'))
    os.rename(t2_tmp_path, os.path.join(final_t2_path, f'{uid}_t2_to_SRI.nii.gz'))

    shutil.rmtree(tmp_path)
