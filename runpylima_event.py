import csv
import time
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


import numpy as np
import pandas as pd

from pyLIMA import event
from pyLIMA import telescopes
from pyLIMA.models import FSBL_model
from pyLIMA.fits import TRF_fit,DE_fit
from pyLIMA.models import pyLIMA_fancy_parameters

from jasmine.files_organizer import ra_and_dec_conversions as radec
import multiprocessing
import sys

import warnings
warnings.filterwarnings('ignore', message = 'Polyfit may be poorly conditioned')


def main(general_path,
         dataset_list,
         event_name_,
         pylima_data_folder_,
         satellite_directory_,
         number_of_cores_=5,
         ld_a1s=[0.56,0.56,0.56]):
    start = time.time()

    event_path = f'{general_path}/{event_name_}'
    data_list = []
    for i in range(len(dataset_list)):
        data_list.append(np.loadtxt(f'{event_path}/Data/{dataset_list[i]}'))
        data_list[i] = data_list[i][:, [2, 0, 1]]
        data_list[i][:,0]+=2450000 # add +2_450_000 for pyLIMA
    print('Using pyLIMA DE')

    file_path = f'{event_path}/Data/event.coordinates'
    event_coordinates = pd.read_csv(file_path, delim_whitespace=True, header=None, names=['RA_HMS', 'Dec_DMS'])
    # Convert RA and Dec to decimal degrees
    ra_deg = radec.ra_hms_to_deg(event_coordinates['RA_HMS'].iloc[0])
    dec_deg = radec.dec_dms_to_deg(event_coordinates['Dec_DMS'].iloc[0])

    your_event = event.Event(ra=ra_deg, dec=dec_deg)
    your_event.name = f'PSPL + PLX Fit'
    telescope_1 = telescopes.Telescope(name='RomanW146',
                                       camera_filter='W146',
                                       lightcurve=data_list[0],
                                       lightcurve_names=['time', 'mag', 'err_mag'],
                                       lightcurve_units=['JD', 'mag', 'mag'])
    telescope_2 = telescopes.Telescope(name='RomanZ087',
                                       camera_filter='Z087',
                                       lightcurve=data_list[1],
                                       lightcurve_names=['time', 'mag', 'err_mag'],
                                       lightcurve_units=['JD', 'mag', 'mag'])
    telescope_3 = telescopes.Telescope(name='RomanK213',
                                       camera_filter='K213',
                                       lightcurve=data_list[2],
                                       lightcurve_names=['time', 'mag', 'err_mag'],
                                       lightcurve_units=['JD', 'mag', 'mag'])

    ### IMPORTANT: Tell the code that Roman is in space!
    # read in ephemerides files
    names = ['time', 'RA','Dec', 'dist', 'deldot']
    t1_ephem = pd.read_csv(f'{satellite_directory_}/satellite1.txt',names=names,comment='$',sep = '\s+')
    t2_ephem = pd.read_csv(f'{satellite_directory_}/satellite2.txt', names=names, comment='$',sep = '\s+')
    t3_ephem = pd.read_csv(f'{satellite_directory_}/satellite3.txt', names=names, comment='$',sep = '\s+')

    telescope_1.location = 'Space'
    telescope_1.spacecraft_name = 'Roman'
    telescope_1.spacecraft_positions['photometry'] = t1_ephem[['time','RA','Dec','dist']].values
    telescope_2.location = 'Space'
    telescope_2.spacecraft_name = 'Roman'
    telescope_2.spacecraft_positions['photometry'] = t2_ephem[['time','RA', 'Dec', 'dist']].values
    telescope_3.location = 'Space'
    telescope_3.spacecraft_name = 'Roman'
    telescope_3.spacecraft_positions['photometry'] = t3_ephem[['time','RA', 'Dec', 'dist']].values

    telescope_1.ld_a1 = ld_a1s[0]
    telescope_2.ld_a1 = ld_a1s[1]
    telescope_3.ld_a1 = ld_a1s[2]

    your_event.telescopes.append(telescope_1)
    your_event.telescopes.append(telescope_2)
    your_event.telescopes.append(telescope_3)
    your_event.find_survey('RomanW146')
    your_event.check_event()
    print(telescope_1.ld_a1,telescope_2.ld_a1,telescope_3.ld_a1)
    #print(telescope_1.bad_data)
    pylima_event_path =f'{pylima_data_folder_}/{event_name_}'
    os.mkdir(pylima_event_path)
    # First do DE Fits + grad for no PLX s ge le 1
    #define model
    FSBL_noPLX = FSBL_model.FSBLmodel(your_event, parallax=['None', 0.0], orbital_motion=['None', 0.0],
                                      fancy_parameters=pyLIMA_fancy_parameters.StandardFancyParameters())

    #s ge1
    DE_fit_ge1 = DE_fit.DEfit(FSBL_noPLX, telescopes_fluxes_method='polyfit', DE_population_size=10,
                              max_iteration=10000, display_progress=True, loss_function='chi2')
    # my_fit.fit_parameters['t0'][1] = [2456840.7437551-100, 22456840.7437551+100]
    DE_fit_ge1.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    DE_fit_ge1.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    DE_fit_ge1.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    DE_fit_ge1.fit_parameters['log_separation'][1] = [np.log10(1), np.log10(5)]
    DE_fit_ge1.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    DE_fit_ge1.fit_parameters['alpha'][1] = [-np.pi, np.pi]

    with multiprocessing.Pool(processes=number_of_cores_) as pool:
        DE_fit_ge1.fit(computational_pool=pool)
    #save DE population
    np.save(f'{pylima_event_path}/results_FSBL_sge1_DE.npy', DE_fit_ge1.fit_results['DE_population'])

    gradient_fit_ge1 = TRF_fit.TRFfit(FSBL_noPLX, loss_function='chi2')
    gradient_fit_ge1.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    gradient_fit_ge1.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_ge1.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_ge1.fit_parameters['log_separation'][1] = [np.log10(1.), np.log10(5.)]
    gradient_fit_ge1.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_ge1.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_ge1.model_parameters_guess = DE_fit_ge1.fit_results['best_model'][0:7]
    gradient_fit_ge1.fit()
    #print fit_results to a file
    with open(f'{pylima_event_path}/results.txt','w') as result_file:
        fit_result = gradient_fit_ge1.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string+=f'{r}\t'
        res_string+=f'{gradient_fit_ge1.fit_results["chi2"]}'
        res_string+='\n'
        result_file.write(res_string)
    # save covariance
    np.save(f'{pylima_event_path}/covmat_FSBL_sge1.npy', gradient_fit_ge1.fit_results['covariance_matrix'])
    del DE_fit_ge1
    #Now try DE

    #s le1
    DE_fit_le1 = DE_fit.DEfit(FSBL_noPLX, telescopes_fluxes_method='polyfit', DE_population_size=10,
                              max_iteration=10000, display_progress=True, loss_function='chi2')
    # my_fit.fit_parameters['t0'][1] = [2456840.7437551-100, 22456840.7437551+100]
    DE_fit_le1.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    DE_fit_le1.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    DE_fit_le1.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    DE_fit_le1.fit_parameters['log_separation'][1] = [np.log10(0.01), np.log10(1)]
    DE_fit_le1.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    DE_fit_le1.fit_parameters['alpha'][1] = [-np.pi, np.pi]

    with multiprocessing.Pool(processes=number_of_cores_) as pool:
        DE_fit_le1.fit(computational_pool=pool)
    #save DE population
    np.save(f'{pylima_event_path}/results_FSBL_sle1_DE.npy', DE_fit_le1.fit_results['DE_population'])

    gradient_fit_le1 = TRF_fit.TRFfit(FSBL_noPLX, loss_function='chi2')
    gradient_fit_le1.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    gradient_fit_le1.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_le1.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_le1.fit_parameters['log_separation'][1] =  [np.log10(0.01), np.log10(1)]
    gradient_fit_le1.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_le1.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_le1.model_parameters_guess = DE_fit_le1.fit_results['best_model'][0:7]
    gradient_fit_le1.fit()
    #print fit_results to a file
    with open(f'{pylima_event_path}/results.txt','a') as result_file:
        fit_result = gradient_fit_le1.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string+=f'{r}\t'
        res_string += f'{gradient_fit_le1.fit_results["chi2"]}'
        res_string += '\n'
        result_file.write(res_string)
    np.save(f'{pylima_event_path}/covmat_FSBL_sle1.npy', gradient_fit_le1.fit_results['covariance_matrix'])
    del DE_fit_le1
    # Now add parallax with gradient fits ...
    # Do s >= 1 first, checking both +/-u0,alpha
    # just use t0 from s>=1 as the reference time, I think it is best to have same for all 4 models
    ref_time = gradient_fit_ge1.fit_results['best_model'][0]
    FSBL_PLX = FSBL_model.FSBLmodel(your_event, parallax=['Full', ref_time], orbital_motion=['None', 0.0],
                                      fancy_parameters=pyLIMA_fancy_parameters.StandardFancyParameters())
    print(ref_time)
    # check +u0 +alpha
    gradient_fit_ge1_PLX_pos = TRF_fit.TRFfit(FSBL_PLX, loss_function='chi2')
    gradient_fit_ge1_PLX_pos.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    gradient_fit_ge1_PLX_pos.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_ge1_PLX_pos.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_ge1_PLX_pos.fit_parameters['log_separation'][1] = [np.log10(1.), np.log10(5.)]
    gradient_fit_ge1_PLX_pos.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_ge1_PLX_pos.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_ge1_PLX_pos.fit_parameters['piEN'][1] = [-1., 1.]
    gradient_fit_ge1_PLX_pos.fit_parameters['piEE'][1] = [-1., 1.]
    initial_condition = np.concatenate((gradient_fit_ge1.fit_results['best_model'][0:7],[0,0]))
    gradient_fit_ge1_PLX_pos.model_parameters_guess = initial_condition
    gradient_fit_ge1_PLX_pos.fit()
    # print fit_results to a file
    with open(f'{pylima_event_path}/results.txt', 'a') as result_file:
        fit_result = gradient_fit_ge1_PLX_pos.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string += f'{r}\t'
        res_string += f'{gradient_fit_ge1_PLX_pos.fit_results["chi2"]}'
        res_string += '\n'
        result_file.write(res_string)
    # save covariance
    np.save(f'{pylima_event_path}/covmat_FSBL_sge1_PLX_pos.npy', gradient_fit_ge1_PLX_pos.fit_results['covariance_matrix'])

    # check -u0 -alpha
    gradient_fit_ge1_PLX_neg = TRF_fit.TRFfit(FSBL_PLX, loss_function='chi2')
    gradient_fit_ge1_PLX_neg.fit_parameters['u0'][1] = [-3, 0]  # PyLima has a short limit for u0
    gradient_fit_ge1_PLX_neg.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_ge1_PLX_neg.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_ge1_PLX_neg.fit_parameters['log_separation'][1] = [np.log10(1.), np.log10(5.)]
    gradient_fit_ge1_PLX_neg.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_ge1_PLX_neg.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_ge1_PLX_neg.fit_parameters['piEN'][1] = [-1., 1.]
    gradient_fit_ge1_PLX_neg.fit_parameters['piEE'][1] = [-1., 1.]
    initial_condition = np.concatenate((gradient_fit_ge1.fit_results['best_model'][0:7],[0,0]))
    # u0 -> -u0
    # alpha -> -alpha
    initial_condition[1] = -initial_condition[1]
    initial_condition[6] = -initial_condition[6]
    gradient_fit_ge1_PLX_neg.model_parameters_guess = initial_condition
    gradient_fit_ge1_PLX_neg.fit()
    # print fit_results to a file
    with open(f'{pylima_event_path}/results.txt', 'a') as result_file:
        fit_result = gradient_fit_ge1_PLX_neg.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string += f'{r}\t'
        res_string += f'{gradient_fit_ge1_PLX_neg.fit_results["chi2"]}'
        res_string += '\n'
        result_file.write(res_string)
    # save covariance
    np.save(f'{pylima_event_path}/covmat_FSBL_sge1_PLX_neg.npy',
            gradient_fit_ge1_PLX_neg.fit_results['covariance_matrix'])

# Now fit s<1
    # check +u0 +alpha
    gradient_fit_le1_PLX_pos = TRF_fit.TRFfit(FSBL_PLX, loss_function='chi2')
    gradient_fit_le1_PLX_pos.fit_parameters['u0'][1] = [0, 3]  # PyLima has a short limit for u0
    gradient_fit_le1_PLX_pos.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_le1_PLX_pos.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_le1_PLX_pos.fit_parameters['log_separation'][1] = [np.log10(0.01), np.log10(1.)]
    gradient_fit_le1_PLX_pos.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_le1_PLX_pos.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_le1_PLX_pos.fit_parameters['piEN'][1] = [-1., 1.]
    gradient_fit_le1_PLX_pos.fit_parameters['piEE'][1] = [-1., 1.]
    initial_condition = np.concatenate((gradient_fit_le1.fit_results['best_model'][0:7],[0,0]))
    gradient_fit_le1_PLX_pos.model_parameters_guess = initial_condition
    gradient_fit_le1_PLX_pos.fit()
    # print fit_results to a file
    with open(f'{pylima_event_path}/results.txt', 'a') as result_file:
        fit_result = gradient_fit_le1_PLX_pos.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string += f'{r}\t'
        res_string += f'{gradient_fit_le1_PLX_pos.fit_results["chi2"]}'
        res_string += '\n'
        result_file.write(res_string)

    # save covariance
    np.save(f'{pylima_event_path}/covmat_FSBL_sle1_PLX_pos.npy',
            gradient_fit_le1_PLX_pos.fit_results['covariance_matrix'])

    # check -u0 -alpha
    gradient_fit_le1_PLX_neg = TRF_fit.TRFfit(FSBL_PLX, loss_function='chi2')
    gradient_fit_le1_PLX_neg.fit_parameters['u0'][1] = [-3, 0]  # PyLima has a short limit for u0
    gradient_fit_le1_PLX_neg.fit_parameters['log_tE'][1] = [np.log10(0.1), np.log10(800)]
    gradient_fit_le1_PLX_neg.fit_parameters['log_rho'][1] = [np.log10(1.0E-7), np.log10(1.)]
    gradient_fit_le1_PLX_neg.fit_parameters['log_separation'][1] = [np.log10(0.01), np.log10(1.)]
    gradient_fit_le1_PLX_neg.fit_parameters['log_mass_ratio'][1] = [-7., 0.]
    gradient_fit_le1_PLX_neg.fit_parameters['alpha'][1] = [-np.pi, np.pi]
    gradient_fit_le1_PLX_neg.fit_parameters['piEN'][1] = [-1., 1.]
    gradient_fit_le1_PLX_neg.fit_parameters['piEE'][1] = [-1., 1.]
    initial_condition = np.concatenate((gradient_fit_le1.fit_results['best_model'][0:7],[0,0]))
    # u0 -> -u0
    # alpha -> -alpha
    initial_condition[1] = -initial_condition[1]
    initial_condition[6] = -initial_condition[6]
    gradient_fit_le1_PLX_neg.model_parameters_guess = initial_condition
    gradient_fit_le1_PLX_neg.fit()
    # print fit_results to a file
    with open(f'{pylima_event_path}/results.txt', 'a') as result_file:
        fit_result = gradient_fit_le1_PLX_neg.fit_results['best_model']
        res_string = ''
        for r in fit_result:
            res_string += f'{r}\t'
        res_string += f'{gradient_fit_le1_PLX_neg.fit_results["chi2"]}'
        res_string += '\n'
        result_file.write(res_string)
    # save covariance
    np.save(f'{pylima_event_path}/covmat_FSBL_sle1_PLX_neg.npy', gradient_fit_le1_PLX_neg.fit_results['covariance_matrix'])
    finish = time.time()

    with open(f'{pylima_event_path}/time.txt', 'a') as time_file:
        time_file.write(f'{finish - start}')
if __name__ == '__main__':
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    event_name = sys.argv[1]
    number_of_process =4
    general_path = 'C:/Users/Trans/pylima_modeling/sample_rtmodel_v2.4/sample_rtmodel_v2.4'
    dataset_list = ['RomanW146sat1.dat', 'RomanZ087sat2.dat', 'RomanK213sat3.dat']
    ld_a1s = a1_list = [0.33, 0.4534, 0.2517]
    # where the data in pylima format will be saved
    pylima_data_folder = 'C:/Users/Trans/pylima_modeling/modeling_results'
    satellite_directory = 'C:/Users/Trans/pylima_modeling/satellitedir/satellitedir'
    main(event_name_=event_name,
         general_path=general_path,
         dataset_list=dataset_list,
         pylima_data_folder_=pylima_data_folder,
         satellite_directory_=satellite_directory,
         number_of_cores_=number_of_process,
         ld_a1s=ld_a1s)











    
    

    




