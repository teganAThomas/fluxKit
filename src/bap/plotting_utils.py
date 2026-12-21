import numpy as np
import matplotlib.pyplot as plt
import astropy.constants as cons
import scipy
from scipy.optimize import curve_fit
import matplotlib.colors as colors
from matplotlib.colors import LogNorm
from matplotlib.colors import SymLogNorm
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
from mpl_toolkits.axes_grid1 import make_axes_locatable
from . import Units
from . import MCSpec
from . import run_multiple_jobs
from . import Image

def blackbody(frequency,temperature,redshift_re=None):
    '''Calculate the blackbody spectrum for a given frequency and temperature.'''
    h = cons.h.cgs.value
    kB = cons.k_B.cgs.value
    c = cons.c.cgs.value
    if redshift_re is not None:
        freq_shift = 1./np.sqrt(1.-2./redshift_re)
    else:
        freq_shift = 1.
    return (2*h*freq_shift*freq_shift*frequency**3/c**2) / (np.exp(h*freq_shift*frequency/(kB*temperature)) - 1)

def fit_blackbody(freqs,luminosities):
    '''Fit a blackbody to the given spectra.'''
    fit_temp, fit_cov = scipy.optimize.curve_fit(blackbody,freqs,luminosities,p0=1e5)
    return fit_temp[0]

def plot_spec_ratio(image, ax=None, labels=None, plot_blackbody=False, temperature=None,area=None, MC_spec=None, MC_spec_args={}, MC_labels=None,freq_units='eV',lum_units='erg'):
    if not isinstance(image, list):
        image = [image]
    
    if labels is not None and not isinstance(labels, list):
        raise TypeError("labels must be a list of strings, not a single string")
    
    if labels is not None and len(labels) != len(image):
        raise ValueError(f"labels must have same length as image list ({len(labels)} != {len(image)})")
    
    #establish Hz as the normal frequency baseline and just apply a frequency_unit throughout
    if freq_units == 'eV':
        frequency_unit = Units.h_ev
        ax.set_xlabel('eV')
    else:
        frequency_unit = 1
        ax.set_xlabel('Hz')
    #establish erg as the normal energy baseline and just apply a lum_unit throughout
    if lum_units == 'eV':
        lum_unit = 1/Units.eV_2_erg
        ax.set_label('eV')
    else:
        lum_unit =1
        ax.set_label('erg')

    for i in range(len(image)):
        frequencies = image[i].frequencies
        L = image[i].get_luminosity()
        if (ax is None) and i==0:
             ax = plt.gca()

    if plot_blackbody:
        if temperature is None:
            temperature = fit_blackbody(frequencies,L)
        bb_freq = np.logspace(np.log10(min(frequencies)), np.log10(max(frequencies)), 100)
        bb_flux = blackbody(bb_freq, temperature)
    
        ax.plot(bb_freq*frequency_unit, (L*frequencies*lum_unit)/bb_flux*bb_freq*lum_unit*area, label='Blacklight/Blackbody (T={0:.2e} K)'.format(temperature))
    

    if MC_spec ==None and len(MC_spec_args)==5:
        MC_spec = MCSpec(MC_spec_args['directory'],MC_spec_args['nproc'],nfreq=MC_spec_args['nfreq'],emin=MC_spec_args['emin'],emax=MC_spec_args['emax'])
    elif MC_spec ==None and len(MC_spec_args)==2:
            MC_spec = MCSpec(MC_spec_args['directory'],MC_spec_args['nproc'])
    if MC_spec != None:
        if not isinstance(MC_spec, list):
            MC_spec = [MC_spec]
        raise UserWarning('correct handling of frequencies for ratio not done yet')
        for i in range(len(MC_spec)):
            ax.errorbar(MC_spec[i].freq*frequency_unit*1e3/Units.h_ev,(L*frequencies*lum_unit)/MC_spec[i].lum*lum_unit,yerr=MC_spec[i].lum_err, label=MC_labels[i] if MC_labels is not None else 'MC Spectrum {0}'.format(i),marker='s')
            
            
    ax.legend()
    ax.set_xlabel('$\\nu$ ['+freq_units+']')
    return ax



def plot_spectra(image, ax=None, labels=None, plot_blackbody=False,redshift_re=None, temperature=None,area=None, MC_spec=None, MC_spec_args={}, MC_labels=None,freq_units='eV',lum_units='erg',Ilow=False,Ihigh=False):
    '''Plot the spectra from one or multiple Image objects. Optionally also plot a blackbody spectrum and/or Monte Carlo spectra with error bars.
    
    Inputs:
    - image: an Image object or list of Image objects to plot
    - ax: a matplotlib axis to plot on (optional)
    - labels: a list of labels for the Image spectra (optional)
    - plot_blackbody: whether to plot a blackbody spectrum (optional)
    - temperature: the temperature to use for the blackbody spectrum (required if plot_blackbody is True)
    - plot_MC: whether to plot Monte Carlo spectra with error bars (optional)
    - MC_spec: a list of MCSpec objects to plot (required if plot_MC is True)
    - MC_labels: a list of labels for the MC spectra (optional)

    Output:
    - im: a list of matplotlib line objects for the Image spectra
    '''
    if not isinstance(image, list):
        image = [image]
    
    if labels is not None and not isinstance(labels, list):
        raise TypeError("labels must be a list of strings, not a single string")
    
    if labels is not None and len(labels) != len(image):
        raise ValueError(f"labels must have same length as image list ({len(labels)} != {len(image)})")

    if ax is None:
        ax = plt.gca()
    
    #establish Hz as the normal frequency baseline and just apply a frequency_unit throughout
    if freq_units == 'eV':
        frequency_unit = Units.h_ev
        ax.set_xlabel('eV')
    else:
        frequency_unit = 1
        ax.set_xlabel('Hz')
    #establish erg as the normal energy baseline and just apply a lum_unit throughout
    if lum_units == 'eV':
        lum_unit = 1/Units.eV_2_erg
        ax.set_label('eV')
    else:
        lum_unit =1
        ax.set_label('erg')

    # Always plot regular I_nu; additionally plot I_low / I_high when requested
    intensity_variants = [(False, False, '')]
    if Ilow:
        intensity_variants.append((True, False, '_low'))
    if Ihigh:
        intensity_variants.append((False, True, '_high'))

    for i in range(len(image)):
        frequencies = image[i].frequencies
        base_label = labels[i] if labels is not None else 'Blacklight {0}'.format(i)
        for use_low, use_high, suffix in intensity_variants:
            L_var,L_err = image[i].get_luminosity(Ilow=use_low, Ihigh=use_high)
            label = base_label + suffix
            #print(L*frequencies*lum_unit,L_err*frequencies*lum_unit)
            #print(frequencies[L_err==0.0]*frequency_unit)
            if(suffix == '' and np.count_nonzero(L_err)>0):
                ax.errorbar(frequencies*frequency_unit, L_var*frequencies*lum_unit,yerr=L_err*frequencies*lum_unit, label=label,marker='.',markersize=4)
            else:
                ax.plot(frequencies*frequency_unit, L_var*frequencies*lum_unit, label=label,marker='.',markersize=4)
            if suffix == '':
                print("blacklight errors ({0}): ".format(label),L_err*frequencies*lum_unit)
                L = L_var  # regular I_nu luminosity, used below for cum lum / blackbody fit
            #ax.axvline(x=frequencies[np.argmax(L*frequencies*lum_unit)]*frequency_unit, color='b', linestyle='--', label='Blacklight Peak nu = {0:.2e} eV'.format(frequencies[np.argmax(L*frequencies*lum_unit)]*frequency_unit))
    print("blacklight cum lum: ",integrate_luminosity(L*lum_unit,frequencies))
        
    
    if plot_blackbody:
        if temperature is None:
            temperature = fit_blackbody(frequencies,L)
        bb_freq = np.logspace(np.log10(min(frequencies)), np.log10(max(frequencies)), 100)
        bb_flux = blackbody(bb_freq, temperature,redshift_re = redshift_re)
        freq_shift = 1./np.sqrt(1.-2./6.0)
        ax.plot(bb_freq*frequency_unit, bb_flux*bb_freq*lum_unit*area, label='Blackbody (T={0:.2e} K)'.format(temperature))
        #ax.axvline(x=bb_freq[np.argmax(freq_shift*freq_shift*bb_flux*bb_freq*lum_unit*area)]*frequency_unit, color='gray', linestyle='--', label='Blackbody Peak nu = {0:.2e} eV'.format(bb_freq[np.argmax(bb_flux*bb_freq*lum_unit*area)]*frequency_unit))
    
        print(np.max(bb_flux*bb_freq*lum_unit*area)/np.max(L*frequencies*lum_unit))
        print("blackbody cum lum: ",integrate_luminosity(bb_flux*area*lum_unit,bb_freq))
     

    if MC_spec ==None and len(MC_spec_args)==5:
        MC_spec = MCSpec(MC_spec_args['directory'],MC_spec_args['nproc'],nfreq=MC_spec_args['nfreq'],emin=MC_spec_args['emin'],emax=MC_spec_args['emax'])
    elif MC_spec ==None and len(MC_spec_args)==2:
            MC_spec = MCSpec(MC_spec_args['directory'],MC_spec_args['nproc'])
    if MC_spec != None:
        if not isinstance(MC_spec, list):
            MC_spec = [MC_spec]
        
        for i in range(len(MC_spec)):
            for j in range(len(MC_spec[i].lum)):
                if MC_spec[i].mu[j] !="sum":
                    ax.errorbar(MC_spec[i].freq*frequency_unit, MC_spec[i].lum[j]*lum_unit,yerr=MC_spec[i].lum_err[j]*lum_unit, label=MC_labels[i] if MC_labels is not None else  f"MC i={np.arccos((MC_spec[i].mu[j]+0.5)/MC_spec[i].nmu)*180./np.pi:.2f}$ ^\\circ$",marker='s',markersize=4)
                else:
                    ax.errorbar(MC_spec[i].freq*frequency_unit, MC_spec[i].lum[j]*lum_unit,yerr=MC_spec[i].lum_err[j]*lum_unit, label=MC_labels[i] if MC_labels is not None else  f"MC $\\sum_i$ ",marker='s',markersize=4)
                    #ax.axvline(x=MC_spec[i].freq[np.argmax(MC_spec[i].lum[j])]*frequency_unit, color='r', linestyle='--', label='MC Peak nu = {0:.2e} eV'.format(MC_spec[i].freq[np.argmax(MC_spec[i].lum[j])]*frequency_unit))
                print("MC lum: ",MC_spec[i].lum[j]*lum_unit)
                print("MC error: ",MC_spec[i].lum_err[j]*lum_unit)
    
            
            
    ax.legend()
    ax.set_xlabel('$\\nu$ ['+freq_units+']')
    ax.set_ylabel('$\\nu L_\\nu$ ['+lum_units+'$/s$]')
    return ax

def plot_manyIncs_spectra(blacklight_path,base_input_file,base_output_name,ninc, ax=None, plot_blackbody=False, temperature=None, MC_spec=None, MC_spec_args={}, MC_labels=None,freq_units='eV',lum_units='erg',overwrite=False):
    outfiles = run_multiple_jobs.run_mult_inclinations(blacklight_path,base_input_file,base_output_name,ninc)
    labels = ["i= "+str(o[-9:-3]) for o in outfiles]
    images = [Image(o) for o in outfiles]
    plot_spectra(images, ax=ax, labels=labels, plot_blackbody=plot_blackbody, temperature=temperature, MC_spec=MC_spec, MC_spec_args=MC_spec_args, MC_labels=MC_labels,freq_units=freq_units,lum_units=lum_units)

def plot_manytimes_spectra(outfiles, outputFig, plot_blackbody=False, temperature=None, MC_spec=None, MC_spec_args={}, MC_labels=None,freq_units='eV',lum_units='erg'):
    labels = ["t= "+str(o[-7:-3]) for o in outfiles]
    images = [Image(o) for o in outfiles]
    fig,ax = plt.subplots(1,1,figsize=(12,8))

    plot_spectra(images, ax=ax, labels=labels, plot_blackbody=False, temperature=None, MC_spec=None, MC_spec_args={}, MC_labels=None,freq_units='eV',lum_units='erg')
    plt.yscale('log')
    plt.xscale('log')
    plt.savefig(outputFig)

ADAPTIVE_BOUND_COLORS = ['cyan', 'lime', 'magenta', 'white', 'deepskyblue', 'yellow']

def _adaptive_block_res(image):
    '''Pixel width of an adaptive block, read from the shape of a level-1 adaptive image.'''
    skip = ('adaptive_block_locs', 'adaptive_positions', 'adaptive_directions')
    for key in image.file.files:
        if key.startswith('adaptive_') and key.endswith('_1') and not key.startswith(skip):
            shape = image.file[key].shape
            if len(shape) >= 3:
                return shape[-1]
    raise RuntimeError('Could not determine the adaptive block size from the file.')

def plot_adaptive_bounds(image, ax, extent, num_blocks_root_linear, linewidth=1.0):
    '''Outline the region covered by each adaptive level (1..adaptive_num_levels) on ax.
    Only the outer edge of each level's refined region is drawn, not every block, with one color
    per level. Each outline is labelled "level l" so ax.legend() can identify them.'''
    from matplotlib.collections import LineCollection
    lines = []
    for l in range(1, image.adaptive_num_levels + 1):
        locs = np.asarray(image.block_locs[l], dtype=int)
        if locs.size == 0:
            continue
        n = num_blocks_root_linear * 2 ** l
        w = (extent[1] - extent[0]) / n
        # Occupancy grid at level-l block resolution, padded so edges at the image border count
        occ = np.zeros((n + 2, n + 2), dtype=bool)
        occ[locs[:, 0] + 1, locs[:, 1] + 1] = True
        inner = occ[1:-1, 1:-1]
        segments = []
        # A cell edge lies on the boundary where the neighbour across it is not refined
        for (dr, dc) in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbour = occ[1 + dr:n + 1 + dr, 1 + dc:n + 1 + dc]
            rows, cols = np.nonzero(inner & ~neighbour)
            x0 = extent[0] + cols * w
            y0 = extent[2] + rows * w
            if dr == -1:    # bottom edge
                seg = [((a, b), (a + w, b)) for a, b in zip(x0, y0)]
            elif dr == 1:   # top edge
                seg = [((a, b + w), (a + w, b + w)) for a, b in zip(x0, y0)]
            elif dc == -1:  # left edge
                seg = [((a, b), (a, b + w)) for a, b in zip(x0, y0)]
            else:           # right edge
                seg = [((a + w, b), (a + w, b + w)) for a, b in zip(x0, y0)]
            segments.extend(seg)
        color = ADAPTIVE_BOUND_COLORS[(l - 1) % len(ADAPTIVE_BOUND_COLORS)]
        lc = LineCollection(segments, colors=color, linewidths=linewidth, label=f'level {l}')
        ax.add_collection(lc)
        lines.append(lc)
    return lines

def plot_image(image,image_name,freq=0,ax=None,axes='rg',logc=False,cmin=None,cmax=None,level=0,title=None,cmap='inferno',adaptiveBounds=False):
    '''Plot an image, optionally overlaying adaptive refinement levels 1..level.

    adaptiveBounds: if True, outline the region covered by each adaptive level (all levels in the
    file, regardless of `level`), one color per level.'''
    if axes == 'rg' or (axes is None and image.mass_msun is None):
        half_width = 0.5 * image.width_rg
        scale_exponent = int('{0:24.16e}'.format(half_width).split('e')[1])
        if scale_exponent in (0, 1):
            scale = 1.0
            x_label = r'$x$ ($GM/c^2$)'
            y_label = r'$y$ ($GM/c^2$)'
        else:
            scale = 10.0 ** scale_exponent
            x_label = r'$x$ ($10^{' + repr(scale_exponent) + r'}\ GM/c^2$)'
            y_label = r'$y$ ($10^{' + repr(scale_exponent) + r'}\ GM/c^2$)'
        half_width /= scale
        extent = np.array((-half_width, half_width, -half_width, half_width))

    # Calculate root grid in cm
    elif axes == 'cm':
        rg = Units.gg_msun * image.mass_msun / Units.c ** 2
        half_width = 0.5 * image.width_rg * rg
        scale_exponent = int('{0:24.16e}'.format(half_width).split('e')[1])
        if scale_exponent in (0, 1):
            scale = 1.0
            x_label = r'$x$ ($\mathrm{cm}$)'
            y_label = r'$y$ ($\mathrm{cm}$)'
        else:
            scale = 10.0 ** scale_exponent
            x_label = r'$x$ ($10^{' + repr(scale_exponent) + r'}\ \mathrm{cm}$)'
            y_label = r'$y$ ($10^{' + repr(scale_exponent) + r'}\ \mathrm{cm}$)'
        half_width /= scale
        extent = np.array((-half_width, half_width, -half_width, half_width))

    # Calculate root grid in muas
    else:
        rg = Units.gg_msun * image.mass_msun / Units.c ** 2
        half_width = np.arctan(0.5 * image.width_rg / (image.distance)) / Units.muas
        scale_exponent = int('{0:24.16e}'.format(half_width).split('e')[1])
        if scale_exponent in (0, 1):
            scale = 1.0
            x_label = r'$x$ ($\mathrm{\mu as}$)'
            y_label = r'$y$ ($\mathrm{\mu as}$)'
        else:
            scale = 10.0 ** scale_exponent
            x_label = r'$x$ ($10^{' + repr(scale_exponent) + r'}\ \mathrm{\mu as}$)'
            y_label = r'$y$ ($10^{' + repr(scale_exponent) + r'}\ \mathrm{\mu as}$)'
        half_width /= scale
        extent = np.array((-half_width, half_width, -half_width, half_width))
    
    if image_name=='I':
        pic = image.get_I(level)
    elif image_name=='Q':
        pic = image.get_Q(level)
    elif image_name=='U':
        pic = image.get_U(level)
    elif image_name=='V':
        pic = image.get_V(level)
    else:
        pic = {l: image.get_Alternate_Image(image_name, l) for l in range(0, level + 1)}

    # Select the requested frequency. Root images are (nfreq, ny, nx) or (ny, nx);
    # adaptive levels are (nfreq, nblocks, block_res, block_res) or (nblocks, block_res, block_res).
    pic = {l: np.asarray(p, dtype=np.float64) for l, p in pic.items()}
    if pic[0].ndim == 3:
        pic[0] = pic[0][freq, :, :]
    for l in range(1, level + 1):
        if pic[l].ndim == 4:
            pic[l] = pic[l][freq, ...]
    zeroPic = pic[0]

    if level > 0:
        # Blacklight block locations are (row, column) in units of the level-l block width,
        # counted from the bottom-left corner of the image.
        block_res = pic[1].shape[-1]
        if zeroPic.shape[-1] % block_res != 0:
            raise RuntimeError(f'Root resolution {zeroPic.shape[-1]} is not a multiple of block size {block_res}.')
        num_blocks_root_linear = zeroPic.shape[-1] // block_res
        block_width = (extent[1] - extent[0]) / num_blocks_root_linear
        extent_adaptive = {}
        for l in range(1, level + 1):
            block_width_level = block_width / 2 ** l
            y_loc = image.block_locs[l][:, 0]
            x_loc = image.block_locs[l][:, 1]
            extent_adaptive[l] = np.stack((extent[0] + x_loc * block_width_level,
                                           extent[0] + (x_loc + 1) * block_width_level,
                                           extent[2] + y_loc * block_width_level,
                                           extent[2] + (y_loc + 1) * block_width_level), axis=1)

        # All levels must share one color scale, otherwise each block is scaled independently
        values = np.concatenate([pic[l].ravel() for l in range(0, level + 1)])
        values = values[np.isfinite(values)]
        if logc:
            values = values[values > 0]
        if cmin is None and values.size > 0:
            cmin = np.min(values)
        if cmax is None and values.size > 0:
            cmax = np.max(values)

    if logc:
        norm = colors.LogNorm(vmin=cmin, vmax=cmax)
    else:
        norm = colors.Normalize(vmin=cmin, vmax=cmax)

    if ax is None:
        ax = plt.gca()

    # Nearest-neighbour interpolation keeps block edges sharp when overlaying adaptive levels
    interpolation = 'nearest' if level > 0 else None
    colorpic = ax.imshow(zeroPic, extent=extent, norm=norm, origin='lower', cmap=cmap,
                         interpolation=interpolation)

    # Overlay adaptive blocks, coarse to fine, so the finest data for each region ends up on top
    for l in range(1, level + 1):
        for block in range(pic[l].shape[0]):
            ax.imshow(pic[l][block, ...], extent=extent_adaptive[l][block, :], norm=norm,
                      origin='lower', cmap=cmap, aspect='equal', interpolation=interpolation)

    if adaptiveBounds and image.adaptive_num_levels > 0:
        if level == 0:
            block_res = _adaptive_block_res(image)
            if zeroPic.shape[-1] % block_res != 0:
                raise RuntimeError(f'Root resolution {zeroPic.shape[-1]} is not a multiple of block size {block_res}.')
            num_blocks_root_linear = zeroPic.shape[-1] // block_res
        plot_adaptive_bounds(image, ax, extent, num_blocks_root_linear)

    if level > 0 or adaptiveBounds:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    #TO DO: add implementation to include proper title
    titles = {'I': '$I_\\nu$', 'Q': '$Q_\\nu$', 'U': '$U_\\nu$', 'V': '$V_\\nu$','sigma_I':'$\\sigma_I$','tau':'$\\tau$','emission':'$j_\\nu$'}
    if title is not None:
        ax.set_title(title)
    else:
        ax.set_title(f"{titles.get(image_name,image_name)} at {image.frequencies[freq]*Units.h_ev:.2e} eV")
    return colorpic


def colorbar(ax: Axes, im: AxesImage):
    """
    Add a color bar aligned to `im` neater than `fig.colorbar(im)`.
    https://stackoverflow.com/a/39938019/8954109
    """

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)

    return ax.figure.colorbar(im, cax=cax, orientation="vertical")

def plot_2Dgeodesic_positions(geodesics,i,j,ax=None,stepNum=5):
    '''Plot 2D geodesic paths as x1 vs x2'''
    geo_x1 = geodesics.data['sample_pos'][i+int(np.sqrt(geodesics.npix))*j,::stepNum,1]
    geo_x2 = geodesics.data['sample_pos'][i+int(np.sqrt(geodesics.npix))*j,::stepNum,2]
    if ax is None:
        ax = plt.gca()
    ax.scatter(geo_x1,geo_x2,c=range(np.shape(geo_x1)[0]))
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    return ax

def plot_3Dgeodesic_positions(geodesics,i,j,coords='cart',stepNum=5):
    '''Plot interactive 3D geodesic paths in native simulation coordinates.'''

    import k3d
    from k3d.colormaps import matplotlib_color_maps
    geo_x1 = geodesics.data['sample_pos'][i+int(np.sqrt(geodesics.npix))*j,::stepNum,1]
    geo_x2 = geodesics.data['sample_pos'][i+int(np.sqrt(geodesics.npix))*j,::stepNum,2]
    geo_x3 = geodesics.data['sample_pos'][i+int(np.sqrt(geodesics.npix))*j,::stepNum,3]
    if coords == 'spherical':
        #convert from spherical to cartesian 
        temp_geo_x1 = geo_x1*np.sin(geo_x2)*np.cos(geo_x3)
        temp_geo_x2 = geo_x1*np.sin(geo_x2)*np.sin(geo_x3)
        temp_geo_x3 = geo_x1*np.cos(geo_x2)
        geo_x1 = temp_geo_x1
        geo_x2 = temp_geo_x2
        geo_x3 = temp_geo_x3
    
    vertices = np.vstack([geo_x1,geo_x2,geo_x3]).T
    plt_line = k3d.points(vertices,color_map=matplotlib_color_maps.Coolwarm,attribute=range(np.shape(geo_x1)[0]))
    plot = k3d.plot()
    plot += plt_line
    return plot

def integrate_luminosity(luminosity, frequencies):
    '''Integrate the luminosity over frequency to get total luminosity.'''
    return np.trapezoid(luminosity, frequencies)

