'''
    File name: compute_mask.py
    Date created: Oct/2023
    Objective:
    Generate WSI binary masks that remove artifacts including but not limited to oil stain, colored ink, dark mark/margin, and cracks.
'''


import numpy as np
import os
import glob
from skimage import color
import tifffile as tff
import dask.array as da
from optparse import OptionParser


def compute_mask(slide_path, out_dir, th_h_l, th_h_u, th_s, th_v):
    
    try:
        img = tff.imread(slide_path)
    except Exception as e:
        print(f'Error: An exception occurred while reading the image: {e}')
        return
    
    assert (th_h_l >= 0) & (th_h_l <= 1), 'Invalid hue threshold.'
    assert (th_h_u >= 0), 'Invalid hue threshold.'
    assert (th_s >= 0) & (th_s <= 1), 'Invalid saturation threshold.'
    assert (th_v >= 0) & (th_v <= 1), 'Invalid value threshold.'
    
    # read the slide in hsv format
    dask_img = da.from_array(img, chunks=(1000,1000,3))
    hsv_img = dask_img.map_blocks(color.rgb2hsv, dtype=float)
    
    # blue mask: filter green and blue ink
    lower_blue = np.array([0.4, 0.1, 0.2])
    upper_blue = np.array([0.7, 1.0, 1.0])
    blue_mask = ((hsv_img >= lower_blue) & (hsv_img <= upper_blue)).all(axis=-1)

    # value/gray mask: filter black marks
    gray_mask = hsv_img[:, :, 2] > th_v

    # saturation & hue masks: filter oil stains
    saturation_mask = hsv_img[:, :, 1] > th_s
    hue_mask_lower = hsv_img[:, :, 0] > th_h_l
    hue_mask_upper = hsv_img[:, :, 0] < th_h_u
    
    # aggregate all masks
    binary_mask = gray_mask & saturation_mask & hue_mask_lower & hue_mask_upper & (~blue_mask)
    binary_mask = binary_mask.compute()
    
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    
    slide_id = os.path.splitext(os.path.basename(slide_path))[0]
    np.savez_compressed(f'{out_dir}/{slide_id}.npz', binary_mask)
    
    print('Slide %s binary mask generated.' % slide_id)


def main():
    
    parser = OptionParser(usage='Usage: %prog [options]')
    
    parser.add_option('-o', '--output', metavar='NAME', dest='out_dir',
        help='output directory of generated masks')
    parser.add_option('-H', '--ThreshHueLower', metavar='THRESHOLD', dest='th_h_l',
        type='float', default=0.8,
        help='Hue mask lower threshold, value range: [0,1]')
    parser.add_option('-U', '--ThreshHueUpper', metavar='THRESHOLD', dest='th_h_u',
        type='float', default=2,
        help='Hue mask upper threshold, value range: [0,1]')
    parser.add_option('-S', '--ThreshSat', metavar='THRESHOLD', dest='th_s',
        type='float', default=0.03,
        help='Saturation mask threshold, value range: [0,1]')
    parser.add_option('-V', '--ThreshVal', metavar='THRESHOLD', dest='th_v',
        type='float', default=0.2,
        help='Value mask threshold, value range: [0,1]')

    (opts, args) = parser.parse_args()

    try:
        path = args[0]
    except IndexError:
        parser.error('Missing slide argument')

    files = glob.glob(path)
    if len(files)==0:
        print(f'Error: Invalid slide path.')
    files = sorted(files)

    for i in range(len(files)):
        slide_path = files[i]
        compute_mask(slide_path, opts.out_dir, opts.th_h_l, opts.th_h_u, opts.th_s, opts.th_v)

    print('End')
    
    
if __name__ == '__main__':
    main()

    