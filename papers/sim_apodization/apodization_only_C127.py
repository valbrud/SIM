import os.path
import pickle
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)
sys.path.append(current_dir)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pickle
from OpticalSystems import System4f3D
from Illumination import IlluminationPlaneWaves2D, IlluminationPlaneWaves3D
from Apodization import TriangularApodizationSIM3D, AutocorrelationApodizationISMpSIM3D
import hpc_utils, utils
from matplotlib_scalebar.scalebar import ScaleBar
black_green = LinearSegmentedColormap.from_list("black_green", ["black", "#00ff00"])
black_magenta = LinearSegmentedColormap.from_list("black_magenta", ["black", "#ff00ff"])


plt.rcParams['font.size'] = 30 
plt.rcParams['axes.titlesize'] = 30    
plt.rcParams['axes.labelsize'] = 30     
plt.rcParams['xtick.labelsize'] = 30   
plt.rcParams['ytick.labelsize'] = 30    
plt.rcParams['legend.fontsize'] = 30   

Nl = 256
Na = 41
wavelength = 525
px_scaled = 82
dx = px_scaled / wavelength
dz = 125 / wavelength

NA = 1.42
nmedium = 1.518
alpha = np.arcsin(NA / nmedium)

fx_cutoff = 2 * NA 
fz_cutoff = nmedium * (1 - np.cos(alpha)) 

rmax = Nl//2 * dx
zmax = Na//2 * dz

psf_size3d = (2 * rmax, 2 * rmax, 2 * zmax)

x = np.linspace(-rmax, rmax, Nl, endpoint = Nl%2)
y = np.linspace(-rmax, rmax, Nl, endpoint = Nl%2)
z = np.linspace(-zmax, zmax, Na, endpoint = Na%2)

for reconstruction in [
    'dense',
    'sparse'
      ]:
    lateral_settings = dict(
        dx= 41,
        units='nm',        
        length_fraction=0.3,
        location='lower left',
        color='white',
        box_alpha=0,        
        label_loc='top',
        font_properties={'size': 15}
        )

    scalebar_axial = ScaleBar(
        dx= 125,
        units='nm',        
        length_fraction=0.8,
        location='lower left',
        color='white',
        rotation='vertical-only',
        scale_loc='right',
        box_alpha=0,        
        label_loc='top',
        font_properties={'size': 15}
        )


    try:
        if not os.path.exists(current_dir + f'/filtered_ft_{reconstruction}.pkl') or not os.path.exists(current_dir + f'./ssnr_calculator_{reconstruction}.pkl'):
            raise FileNotFoundError(f"Required files 'filtered_ft_{reconstruction}.pkl' or 'ssnr_calculator_{reconstruction}.pkl' not found.")
        
        ssnr_calc = pickle.load(open(current_dir + f'/ssnr_calculator_{reconstruction}.pkl', 'rb'))
        filtered_ft = pickle.load(open(current_dir + f'/filtered_ft_{reconstruction}.pkl', 'rb'))

        filtered = hpc_utils.wrapped_ifftn(filtered_ft).real
        # fig, ax, slider = utils.imshow3D(np.log1p(10**8 * np.abs(ssnr)), cmap=black_green, axis='x', vmin=0, vmax=np.log1p(10**8 * np.abs(ssnr).max()))
        # plt.show()

        q_cut_off_lateral = ssnr_calc.compute_cut_off_lateral()
        q_cut_off_axial = ssnr_calc.compute_cut_off_axial()

        if not os.path.exists(current_dir + f'/Figures/experiments/apodization_triangular_{reconstruction}.pkl'):
            apodization_triangular = TriangularApodizationSIM3D(ssnr_calc.optical_system, ssnr_calc.illumination, Ndense=101)
            with open(current_dir + f'/Figures/experiments/apodization_triangular_{reconstruction}.pkl', "wb") as f:
                pickle.dump(apodization_triangular, f)
        else:
            with open(current_dir + f'/Figures/experiments/apodization_triangular_{reconstruction}.pkl', "rb") as f:
                apodization_triangular = pickle.load(f)

        apodized_triangular_ft = apodization_triangular.apodization_function * filtered_ft
        apodized_triangular = hpc_utils.wrapped_ifftn(apodized_triangular_ft).real / 10**3

        apodization_ISM = AutocorrelationApodizationISMpSIM3D(ssnr_calc.optical_system, q_cut_off_lateral, q_cut_off_axial, 1.)
        apodization_function = np.where(apodization_triangular.apodization_function > 1e-6, apodization_ISM.apodization_function, 0)
        apodized_ISM_ft = apodization_function * filtered_ft
        apodized_ISM = hpc_utils.wrapped_ifftn(apodized_ISM_ft).real / 10**3

        apodization_ISMp = AutocorrelationApodizationISMpSIM3D(ssnr_calc.optical_system, q_cut_off_lateral, q_cut_off_axial, 1.15)
        apodization_function = np.where(apodization_triangular.apodization_function > 1e-6, apodization_ISMp.apodization_function, 0)
        apodized_ISMp_ft = apodization_function * filtered_ft
        apodized_ISMp = hpc_utils.wrapped_ifftn(apodized_ISMp_ft).real / 10**3


        # negativity_hist_triangular = np.histogram(apodized_triangular[apodized_triangular < 0], bins=100)
        # negativity_hist_autocorrelation = np.histogram(apodized_autocorrelation[apodized_autocorrelation < 0], bins=500)
        # plt.plot(negativity_hist_triangular[1][:-1], negativity_hist_triangular[0])
        # plt.show()
        # plt.plot(negativity_hist_autocorrelation[1][:-1], negativity_hist_autocorrelation[0])
        # plt.show()
        # offset_triangular = np.mean(negativity_hist_triangular[1][np.argmax(negativity_hist_triangular[0]):np.argmax(negativity_hist_triangular[0]) + 2])
        # offset_autocorrelation = np.mean(negativity_hist_autocorrelation[1][np.argmax(negativity_hist_autocorrelation[0]):np.argmax(negativity_hist_autocorrelation[0]) + 2])
        # print('Most frequent negative value, triangular:', offset_triangular)
        # print('Most frequent negative value, autocorrelation:', offset_autocorrelation)
        # apodized_triangular -= offset_triangular
        # apodized_autocorrelation -= offset_autocorrelation


        print('Reconstruction {}'.format(reconstruction))
        for name, volume in (('TRIANGUALAR', apodized_triangular), ('ISM', apodized_ISM), ('ISMp', apodized_ISMp)):
            negative = volume[volume < 0]
            print(f'APODIZATION TOTAL {name}, negative pixels', negative.size, np.round(negative.size / volume.size * 100, 3), "%")
            print(f'Negativity level total {name}', np.round(np.abs(negative.sum() / volume[volume > 0].sum()) * 100, 3), "%")
            print(f'Max {name}, ', volume.max(), f'Min {name}, ', volume.min())
            print(f'Most negative {name}, ', volume.min(), "maximum negativity level", np.round(np.abs(volume.min() / volume.max()) * 100, 3), "%")
        
        colormap = black_green if reconstruction == 'dense' else black_magenta
        fig, ax = plt.subplots(1, 3, figsize=(30, 12))
        ax[0].set_axis_off()
        ax[1].set_axis_off()
        ax[2].set_axis_off()
        ax[0].add_artist(ScaleBar(**lateral_settings))
        im_triangular = ax[0].imshow(apodized_triangular[:, :, apodized_triangular.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_triangular.min(), vmax=apodized_triangular.max())
        im_ISM = ax[1].imshow(apodized_ISM[:, :, apodized_ISM.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_ISM.min(), vmax=apodized_ISM.max())
        im_ISMp = ax[2].imshow(apodized_ISM[:, :, apodized_ISM.shape[2] // 2], cmap=colormap, origin='lower', vmin=apodized_ISM.min(), vmax=apodized_ISM.max())
        # plt.colorbar(im_triangular, ax=ax[0], fraction=0.046, pad=0.04)
        # plt.colorbar(im_ISM, ax=ax[1], fraction=0.046, pad=0.04)
        # plt.colorbar(im_ISMp, ax=ax[2], fraction=0.046, pad=0.04)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0.12, wspace=0.02)
        slider_apodized = utils.wrap_axes3d(
            ax,
            [
            apodized_triangular, 
            apodized_ISM, 
            apodized_ISMp
            ],
            axis='z',
        )

        utils.save_axes3d(ax, current_dir + f'./Figures/experiments/reconstructed_stack_{reconstruction}.mp4', dpi=300)

        nx, ny, nz = apodized_triangular.shape
        fig, ax = plt.subplots(
            2, 3,
            gridspec_kw={
                'height_ratios': [nz * 125 / (nx * 41), nx / ny],
                'hspace': 0.025,
                'wspace': 0.02,
            }, 
            figsize=(30, 20)
        )
        for axis in ax.flat:
            axis.set_axis_off()
        for axis in ax[0]:
            axis.set_anchor('S')
        for axis in ax[1]:
            axis.set_anchor('N')
        ax[0, 0].add_artist(scalebar_axial)
        ax[1, 0].add_artist(ScaleBar(**lateral_settings))
        for i, volume in enumerate((apodized_triangular, apodized_ISM, apodized_ISMp)):
            axial_slice = volume[:, volume.shape[1] // 2, :].T
            lateral_slice = volume[:, :, volume.shape[2] // 2]
            ax[0, i].imshow(axial_slice, cmap=colormap, origin='upper', aspect=125/41,
                            vmin=axial_slice.min(), vmax=axial_slice.max())
            ax[1, i].imshow(lateral_slice, cmap=colormap, origin='lower',
                            vmin=lateral_slice.min(), vmax=lateral_slice.max())
        fig.savefig(current_dir + f"/Figures/experiments/reconstructed_slice_{reconstruction}.png", bbox_inches='tight', pad_inches = 0, dpi=300)
        print('Reconstruction {} slices'.format(reconstruction))
        for name, volume in (('TRIANGULAR', apodized_triangular), ('ISM', apodized_ISM), ('ISMp', apodized_ISMp)):
            for orientation, slice_data in (
                ('AXIAL', volume[:, volume.shape[1] // 2, :].T),
                ('LATERAL', volume[:, :, volume.shape[2] // 2]),
            ):
                negative = slice_data[slice_data < 0]
                label = f'{name} {orientation}'
                print(f'APODIZATION SLICE {label}, negative pixels', negative.size, np.round(negative.size / slice_data.size * 100, 3), "%")
                print(f'Negativity level total {label}', np.round(np.abs(negative.sum() / slice_data[slice_data > 0].sum()) * 100, 3), "%")
                print(f'Max {label}, ', slice_data.max(), f'Min {label}, ', slice_data.min())
                print(f'Most negative {label}, ', slice_data.min(), "maximum negativity level", np.round(np.abs(slice_data.min() / slice_data.max()) * 100, 3), "%")

        
        del apodization_ISM, apodization_triangular, ssnr_calc, filtered_ft
        del apodized_triangular, apodized_ISM, apodized_ISMp, apodized_triangular_ft, im_triangular, im_ISM, im_ISMp, slider_apodized, volume, axial_slice, lateral_slice, slice_data, negative
    except FileNotFoundError as e:
        print(e, "Skipping dense reconstruction moving to the sparse one...")
