import numpy as np
import astropy.constants as cons

class Image:
    
    '''Class for loading and manipulating images from .npz files.'''
    h_ev = 4.135667662e-15
    eV_2_erg = 1.60218e-12
    h_erg = 6.626e-27
    kB=cons.k_B.cgs.value
    c = 2.99792458e10
    gg_msun = 1.32712440018e26


    def __init__(self,filename):
        '''Initialize the Image object by loading the .npz file and reading metadata.'''
        self.filename = filename
        if self.filename[-4:]=='.npz':
            try:
                self.file = np.load(self.filename)
            except:
                raise RuntimeError('File not found or otherwise unable to be read by numpy.')
        else:
            raise NotImplementedError('File format not supported yet. Sorry!')
        
        self.frequencies = self.file['frequency'][:]
        self.mass_msun = self.file['mass_msun'][0]
        self.width_rg = self.file['width'][0]
        self.distance = self.file['distance'][0]
        try:
            self.file['Q_nu']
            self.polarization = True
        except KeyError:
            self.polarization = False
        
        try:
            self.file['sigma_I']
            self.error = True
        except KeyError:
            self.error = False
        

        self.adaptive_num_levels = int(self.file['adaptive_num_levels'][0])
        
        if self.adaptive_num_levels > 0:
            self.adaptive_num_blocks = {}
            self.block_locs = {}
            self.adaptive_num_blocks[0] = int(self.file['adaptive_num_blocks'][0])
            
            for level in range(1, self.adaptive_num_levels + 1):
                self.adaptive_num_blocks[level] = int(self.file['adaptive_num_blocks'][level])
                self.block_locs[level] = self.file['adaptive_block_locs_{0}'.format(level)][:]
        self.image = None
        
    def _read_with_freq_axis(self, key, level):
        '''Read an image array, adding the frequency axis that Blacklight omits for
        single-frequency outputs. Root images become (nfreq, ny, nx); adaptive images
        become (nfreq, nblocks, block_res, block_res).'''
        arr = self.file[key][:]
        full_ndim = 3 if level == 0 else 4
        if arr.ndim == full_ndim - 1:
            arr = arr[None, ...]
        return arr

    def _check_level(self, level):
        if level < 0 or level > self.adaptive_num_levels:
            raise ValueError(f'level must be between 0 and {self.adaptive_num_levels}, got {level}')
        
    def load_image(self):
        '''Load the stokes parameters (and sigma_I) from the .npz file into a dictionary keyed by
        level. Each entry has shape (5, nfreq, ...) with components I, Q, U, V, sigma_I; missing
        components are filled with NaN.'''
        if self.image is not None:
            return self.image
        self.image = {}
        for level in range(0, self.adaptive_num_levels + 1):
            prefix = '' if level == 0 else 'adaptive_'
            suffix = '' if level == 0 else '_{0}'.format(level)
            i_nu = self._read_with_freq_axis(prefix + 'I_nu' + suffix, level)
            nan_image = np.full(i_nu.shape, np.nan)
            if self.polarization:
                q_nu = self._read_with_freq_axis(prefix + 'Q_nu' + suffix, level)
                u_nu = self._read_with_freq_axis(prefix + 'U_nu' + suffix, level)
                v_nu = self._read_with_freq_axis(prefix + 'V_nu' + suffix, level)
            else:
                q_nu = u_nu = v_nu = nan_image
            # Blacklight only writes sigma_I for the root image
            if self.error and level == 0:
                sigma_I = self._read_with_freq_axis('sigma_I', level)
            else:
                sigma_I = nan_image
            self.image[level] = np.stack((i_nu, q_nu, u_nu, v_nu, sigma_I))
        return self.image

    def _get_component(self, component, level):
        self._check_level(level)
        self.load_image()
        return {l: self.image[l][component] for l in range(0, level + 1)}
    
    def get_I(self, level=0):
        '''Get the intensity image for levels 0..level as a dict keyed by level. Root level has shape
        (nfreq, ny, nx); adaptive levels have shape (nfreq, nblocks, block_res, block_res).'''
        return self._get_component(0, level)

    def get_Q(self, level=0):
        '''Get the Q Stokes parameter for levels 0..level.'''
        if not self.polarization:
            raise RuntimeError('No polarization data in file.')
        return self._get_component(1, level)
    
    def get_U(self, level=0):
        '''Get the U Stokes parameter for levels 0..level.'''
        if not self.polarization:
            raise RuntimeError('No polarization data in file.')
        return self._get_component(2, level)
    
    def get_V(self, level=0):
        '''Get the V Stokes parameter for levels 0..level.'''
        if not self.polarization:
            raise RuntimeError('No polarization data in file.')
        return self._get_component(3, level)
    
    def get_sigmaI(self,level=0):
        '''Get the Monte Carlo intensity error for levels 0..level (zeros where not available).'''
        sigma = self._get_component(4, level)
        return {l: np.nan_to_num(s, nan=0.0) for l, s in sigma.items()}
    
    def _get_band_image(self, image_name, level=0):
        '''Get a two-band intensity image (I_low or I_high) as a dict keyed by level,
        with the same shape as get_I() (nfreq, ny, nx for the root level).'''
        I = {}
        for l in range(0, level + 1):
            band = np.asarray(self.get_Alternate_Image(image_name, level=l))
            # Single-frequency files are written without a frequency axis; add it back to match get_I
            if band.ndim == (2 if l == 0 else 3):
                band = band[None, ...]
            I[l] = band
        return I

    def get_I_low(self, level=0):
        '''Get the low-band intensity image, shaped like get_I().'''
        return self._get_band_image('I_low', level)

    def get_I_high(self, level=0):
        '''Get the high-band intensity image, shaped like get_I().'''
        return self._get_band_image('I_high', level)

    def get_Alternate_Image(self, image_name, level=0):
        '''Get an alternate image (eg. optical depth) at a single level.'''
        try:
            self._check_level(level)
            if level == 0:
                try:
                    return self.file[image_name][:]
                except KeyError:
                    return self.file[f'{image_name}_0'][:]
            return self.file[f'adaptive_{image_name}_{level}'][:]
        except Exception as e:
            raise RuntimeError(f"{image_name} level {level} not found. Error: {e}")

    def _adaptive_masks(self, num_blocks_root_linear):
        '''Return root block locations and, for each level, a boolean array that is True for blocks
        not covered by refined blocks at the next level (Blacklight refines a block into 4 children).'''
        block_locs = dict(self.block_locs)
        num_root_blocks = num_blocks_root_linear ** 2
        root_index = np.arange(num_root_blocks)
        block_locs[0] = np.stack((root_index // num_blocks_root_linear,
                                  root_index % num_blocks_root_linear), axis=1)
        masks = {}
        for l in range(0, self.adaptive_num_levels + 1):
            masks[l] = np.ones(len(block_locs[l]), dtype=bool)
        for l in range(1, self.adaptive_num_levels + 1):
            refined = {(int(y) // 2, int(x) // 2) for y, x in block_locs[l]}
            for block, (y, x) in enumerate(block_locs[l - 1]):
                if (int(y), int(x)) in refined:
                    masks[l - 1][block] = False
        return masks

    def _get_adaptive_flux(self):
        '''Flux from an adaptively refined image, counting each sky region once at its finest level.'''
        I = self.get_I(self.adaptive_num_levels)
        sigma = self.get_sigmaI(self.adaptive_num_levels)
        num_freq = len(self.frequencies)

        # Disassemble the root image into blocks matching the adaptive block size
        block_res = I[1].shape[-1]
        root_res = I[0].shape[-1]
        if root_res % block_res != 0:
            raise RuntimeError(f'Root resolution {root_res} is not a multiple of block size {block_res}.')
        num_blocks_root_linear = root_res // block_res

        def to_blocks(root):
            blocks = root.reshape(num_freq, num_blocks_root_linear, block_res,
                                  num_blocks_root_linear, block_res)
            blocks = np.swapaxes(blocks, 2, 3)
            return blocks.reshape(num_freq, num_blocks_root_linear ** 2, block_res, block_res)

        I = dict(I)
        sigma = dict(sigma)
        I[0] = to_blocks(I[0])
        sigma[0] = to_blocks(sigma[0])

        masks = self._adaptive_masks(num_blocks_root_linear)

        # Angular width, matching the non-adaptive calculation
        image_width = 2 * np.arctan(0.5 * self.width_rg / self.distance)
        block_width_root = image_width / num_blocks_root_linear

        flux = np.zeros(num_freq)
        flux_var = np.zeros(num_freq)
        nan_found = False
        for l in range(0, self.adaptive_num_levels + 1):
            block_area = (block_width_root / 2 ** l) ** 2
            blocks = I[l][:, masks[l], :, :]
            sig = sigma[l][:, masks[l], :, :]
            if blocks.size == 0:
                continue
            finite = np.isfinite(blocks)
            if not np.all(finite):
                nan_found = True
            # Per-block mean over finite pixels; blocks with no finite pixels contribute nothing
            n_finite = np.sum(finite, axis=(2, 3))
            block_sum = np.sum(np.where(finite, blocks, 0.0), axis=(2, 3))
            block_mean = np.divide(block_sum, n_finite, out=np.zeros_like(block_sum), where=n_finite > 0)
            flux += np.sum(block_mean, axis=1) * block_area
            sig_sq_sum = np.sum(np.where(finite, sig, 0.0) ** 2, axis=(2, 3))
            block_var = np.divide(sig_sq_sum, n_finite ** 2, out=np.zeros_like(sig_sq_sum), where=n_finite > 0)
            flux_var += np.sum(block_var, axis=1) * block_area ** 2

        if nan_found:
            print('Warning: ignoring NaN')
        return flux, np.sqrt(flux_var)

    def get_flux(self,Ilow=False,Ihigh=False):
        '''Calculate the spatially-averaged flux from the image.
        
        Inputs: 
        - distance: distance to the source in gravitational radii
        Outputs:
        - flux in erg/s/cm^2/Hz
        '''
        if self.adaptive_num_levels > 0:
            if Ilow or Ihigh:
                raise NotImplementedError('Blacklight does not write adaptive I_low/I_high images yet.')
            return self._get_adaptive_flux()

        else:
            if(Ilow):
                image = self.get_I_low()[0]
                error = np.zeros_like(image)  # no errors for the low band
                image_width = 2 * np.arctan(0.5 * self.width_rg / self.distance)
            elif(Ihigh):
                image = self.get_I_high()[0]
                error = np.zeros_like(image)  # no errors for the high band
                image_width = 2 * np.arctan(0.5 * self.width_rg / self.distance)
            else:
                image = self.get_I()[0]
                error = self.get_sigmaI()[0]
                image_width = 2 * np.arctan(0.5 * self.width_rg / self.distance)

            flux = np.array([])
            flux_err = np.array([])

            for freq in range(len(self.frequencies)):
                tempImage = np.copy(image[freq, :, :])
                tempImageErr = np.copy(error[freq, :, :])
                
                flux = np.append(flux,np.nanmean(tempImage[np.isfinite(tempImage)]) * image_width ** 2)
                #print(np.sqrt(np.nansum(tempImageErr[np.isfinite(tempImageErr)]**2)) * (image_width ** 2)/np.shape(tempImageErr[np.isfinite(tempImageErr)])[0],np.nanmean(tempImageErr[np.isfinite(tempImageErr)]**2)* (image_width ** 2))
                flux_err = np.append(flux_err,np.sqrt(np.nansum(tempImageErr[np.isfinite(tempImageErr)]**2)) * (image_width ** 2)/np.shape(tempImageErr[np.isfinite(tempImageErr)])[0])

        return flux,flux_err

    def get_luminosity(self,Ilow=False,Ihigh=False):
        '''Calculate the luminosity from the flux and distance.

        Inputs: 
        - distance: distance to the source in gravitational radii
        Outputs:
        - luminosity in erg/s/Hz
        '''
        flux,flux_err = self.get_flux(Ilow=Ilow, Ihigh=Ihigh)
        rg = self.gg_msun * self.mass_msun / (self.c ** 2)
        luminosity = 2*((rg*self.distance)**2)*flux
        return luminosity,2*((rg*self.distance)**2)*flux_err


        
        

        
        
