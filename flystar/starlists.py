import warnings
import numpy as np
import astropy.table
from astropy.table import Table, Column, MaskedColumn

try:
    set
except NameError:
    from sets import Set as set

def restrict_by_name(table1, table2):
    """
    find stars with same name in two table.

    Input
    ------
    table1: astropy.table
        contains name,m,x,y,xe,ye,vx,vy,vxe,vye,t0

    table2: astropy.table
        ontains name,m,x,y,xe,ye


    Output
    ------
    -Array with indicies of named stars in table1
    -Array with indicies of named stars from table2
    -Number of named stars
    """

    name1 = table1['name']
    name2 = table2['name']

    Name = np.intersect1d(name1, name2)
    # trim out stars begin with 'star'
    idx = []
    for i in range(len(Name)):
        name = Name[i]
        if name[0:4] != 'star':
            idx.append(i)
    Name = Name[idx]

    # Integer dtype, so the indices stay valid even when no names match.
    idx1 = np.array([list(name1).index(i) for i in Name], dtype=int)
    idx2 = np.array([list(name2).index(i) for i in Name], dtype=int)

    return idx1, idx2, len(idx1)

def restrict_by_area(table1, area, exclude=False):
    """
    Restrict starlist to those within a specific area. Returns the
    indicies of the stars in table1 that fulfill this criteria. Area and table1
    positions must be in consistent units in order for this to work.

    Parameters
    ----------
    table1: astropy table
         Starlist to be restricted. Must have standard column headers
         (i.e. x, y)
    area: 2x2 array [[x1, x2], [y1, y2]]
        X and Y coordinate range to restric the stars too. Only stars with
        coordinates with x1 < X < x2 and y1 < Y < y2 will be allowed. We
        assume the area is given in same units as the table1 positions.
        i.e., x1 = xmin, x2 = xmax; y1 = ymin, y2 = ymax
    exclude: boolean (default=False), optional
        If true, *exclude* the stars that fall within the given area. If false,
        then only return stars that fall within the given area

    Output
    ------
    array of indicies corresponding to stars which are within the designated
    area, by default False.
    """
    # Extract star coordinates
    xpos = table1['x']
    ypos = table1['y']

    # Extract desired coordinate ranges
    x_range = area[0]
    y_range = area[1]

    # Apply restriction
    if not exclude:
        good = np.where( (xpos > x_range[0]) & (xpos < x_range[1]) &
                      (ypos > y_range[0]) & (ypos < y_range[1]) )

    else:
        good = np.where( ( (xpos < x_range[0]) | (xpos > x_range[1]) ) &
                         ( (ypos < y_range[0]) | (ypos > y_range[1]) ) )

    return good[0]

def restrict_by_use(label_mat, starlist_mat, idx_label, idx_starlist):
    """
    Restrict matching starlist to only those where the label_mat['use'] > 2.
    This behaves the same way as the -restrict flag in java align.

    Return the indicies corresponding to the stars that fulfill this condition.

    Parameters:
    -----------
    label_mat: astropy table
         Label.dat table containing the matched stars. Must have standard
         column headers. Rows are assumed to match the starlist.

    starlist_mat: astropy table
         Reference table containing the matched stars. Must have standard column
         headers. Rows are assumed to match the label.dat file

    idx_label: array of indicies
        Indicies of the matched stars in the label catalog

    idx_starlist: array of indicies
        Indicies of the matched stars in the starlist.

    Output:
    -------
    idx_label_f: array of indicies in the label catalog that fulfill the restrict
    condition

    idx_starlist_f: array of indicies in the starlist that fulfill the restrict
    condition


    label_trim: astropy table
         label table with only use > 2 stars

    starlist_trim: astropy table
         reference table with only stars that correspond to use > 2 stars
         in the label_mat table.

    """
    print( 'Restrict option activated')

    # Among label.dat matched stars, determine which are allowed by -restrict
    idx_restrict = np.where(label_mat['use'] !='0')

    # Update the indicies of the matched stars to only include those which
    # pass the restrict condition
    idx_label_f = idx_label[idx_restrict]
    idx_starlist_f = idx_starlist[idx_restrict]

    # Restrict tables to only these stars.
    #label_orig_trim = label_mat_orig[idx_restrict]
    #label_trim = label_mat[idx_restrict]
    #starlist_trim = starlist_mat[idx_restrict]

    #return label_orig_trim, label_trim, starlist_trim
    print( 'Restrict option activated')
    print(( 'Keeping {0} of {1} stars'.format(len(idx_restrict),
                                            len(label_mat))))

    return idx_label_f, idx_starlist_f


def read_label(labelFile, prop_to_time=None, flipX=True):
    """
    Read in a label.dat file, rename columns with standard
    names. Use velocities to convert positions into epoch
    t0, and then flip x positions and velocities such that
    +x is to the west.

    Update values in columns of position and velocity

    Parameters
    ----------
    labelFile: text file. containing
        col1: name
        col2: mag
        col3: x0 (arcsec)
        col4: y0 (arcsec)
        col5: x0err
        col6: y0err
        col7: vx (mas/yr)
        col8: vy (mas/yr)
        col9: vxerr
        col10: vyerr
        col11: t0
        col12: use
        col13: r0 (arcsec)
    prop_to_time: None or float (default = None), optional
        If float, use velocities to propogate positions to defined time, by default None.
    flipX: boolean (default = True), optional
         If true, multiply the x positions and velocities by -1.0. This is
         useful when label.dat has +x to the east, while reference starlist
         has +x to the west.

    #OLD# tref: reference epoch that label.dat is converted to.

    Output
    ------
    labelFile: astropy.table.
    containing name, m, x0, y0, x0e, y0e, vx, vy, vxe, vye, t0, use, r0,
    (if prop_to_time: x, y, xe, ye, t)

    x and y is in arcsec,
    converted to tref epoch,
    *(-1) so it increases to west

    vx, vy, vxe, vye is converted to arcsec/yr

    """
    t_label = Table.read(labelFile, format='ascii.no_header')
    t_label.rename_column('col1', 'name')
    t_label.rename_column('col2', 'm')
    t_label.rename_column('col3', 'x0')
    t_label.rename_column('col4', 'y0')
    t_label.rename_column('col5', 'x0_err')
    t_label.rename_column('col6', 'y0_err')
    t_label.rename_column('col7', 'vx')
    t_label.rename_column('col8', 'vy')
    t_label.rename_column('col9', 'vx_err')
    t_label.rename_column('col10','vy_err')
    t_label.rename_column('col11','t0')
    t_label.rename_column('col12','use')
    t_label.rename_column('col13','r0')

    # Convert velocities from mas/yr to arcsec/year
#    t_label['vx'] *= 0.001
#    t_label['vy'] *= 0.001
#    t_label['vx_err'] *= 0.001
#    t_label['vy_err'] *= 0.001
    t_label['vx'] = t_label['vx'] * 0.001
    t_label['vy'] = t_label['vy'] * 0.001
    t_label['vx_err'] = t_label['vx_err'] * 0.001
    t_label['vy_err'] = t_label['vy_err'] * 0.001

    # propogate to prop_to_time if prop_to_time is given
    if prop_to_time != None:
        x0 = t_label['x0']
        x0e = t_label['x0_err']
        vx = t_label['vx']
        vxe = t_label['vx_err']
        y0 = t_label['y0']
        y0e = t_label['y0_err']
        vy = t_label['vy']
        vye = t_label['vy_err']
        t0 = t_label['t0']
        t_label['x'] = x0 + vx*(prop_to_time - t0)
        t_label['y'] = y0 + vy*(prop_to_time - t0)
        t_label['xe'] = np.sqrt(x0e**2 + (prop_to_time - t0)**2 * vxe**2)
        t_label['ye'] = np.sqrt(y0e**2 + (prop_to_time - t0)**2 * vye**2)
        t_label['x'].format = '.5f'
        t_label['y'].format = '.5f'
        t_label['xe'].format = '.5f'
        t_label['ye'].format = '.5f'

    # flip the x axis if flipX is True
    if flipX == True:
        t_label['x0'] = t_label['x0'] * (-1.0)
        t_label['vx'] = t_label['vx'] * (-1.0)
        if prop_to_time != None:
            t_label['x'] = t_label['x'] * (-1.0)

    return t_label

def read_label_accel(labelFile, prop_to_time=None, flipX=True):
    """
    Read in a label.dat file, rename columns with standard
    names. Use velocities to convert positions into epoch
    t0, and then flip x positions and velocities such that
    +x is to the west.

    Update values in columns of position and velocity

    Parameters
    ----------
    labelFile: text file. containing
        col1: name
        col2: mag
        col3: x0 (arcsec)
        col4: y0 (arcsec)
        col5: x0err
        col6: y0err
        col7: vx (mas/yr)
        col8: vy (mas/yr)
        col9: vxerr
        col10: vyerr
        col7: ax (mas/yr)
        col8: ay (mas/yr)
        col9: axerr
        col10: ayerr
        col11: t0
        col12: use
        col13: r0 (arcsec)
    prop_to_time: None or float (default = None), optional
        If float, use velocities to propogate positions to defined time, by default None.
    flipX: boolean (default = True), optional
         If true, multiply the x positions and velocities by -1.0. This is
         useful when label.dat has +x to the east, while reference starlist
         has +x to the west.

    #OLD# tref: reference epoch that label.dat is converted to.

    Output
    ------
    labelFile: astropy.table.
    containing name, m, x0, y0, x0e, y0e, vx, vy, vxe, vye, t0, use, r0,
    (if prop_to_time: x, y, xe, ye, t)

    x and y is in arcsec,
    converted to tref epoch,
    *(-1) so it increases to west

    vx, vy, vxe, vye is converted to arcsec/yr

    """
    t_label = Table.read(labelFile, format='ascii.no_header')
    t_label.rename_column('col1', 'name')
    t_label.rename_column('col2', 'm')
    t_label.rename_column('col3', 'x0')
    t_label.rename_column('col4', 'y0')
    t_label.rename_column('col5', 'x0_err')
    t_label.rename_column('col6', 'y0_err')
    t_label.rename_column('col7', 'vx')
    t_label.rename_column('col8', 'vy')
    t_label.rename_column('col9', 'vx_err')
    t_label.rename_column('col10','vy_err')
    t_label.rename_column('col11', 'ax')
    t_label.rename_column('col12', 'ay')
    t_label.rename_column('col13', 'axe')
    t_label.rename_column('col14','aye')
    t_label.rename_column('col15','t0')
    t_label.rename_column('col16','use')
    t_label.rename_column('col17','r0')

    # Convert velocities from mas/yr to arcsec/year
#    t_label['vx'] *= 0.001
#    t_label['vy'] *= 0.001
#    t_label['vx_err'] *= 0.001
#    t_label['vy_err'] *= 0.001
    t_label['vx'] = t_label['vx'] * 0.001
    t_label['vy'] = t_label['vy'] * 0.001
    t_label['vx_err'] = t_label['vx_err'] * 0.001
    t_label['vy_err'] = t_label['vy_err'] * 0.001

    t_label['ax'] = t_label['ax'] * 0.001
    t_label['ay'] = t_label['ay'] * 0.001
    t_label['axe'] = t_label['axe'] * 0.001
    t_label['aye'] = t_label['aye'] * 0.001

    # propogate to prop_to_time if prop_to_time is given
    if prop_to_time != None:
        x0 = t_label['x0']
        x0e = t_label['x0_err']
        vx = t_label['vx']
        vxe = t_label['vx_err']
        ax = t_label['ax']
        axe = t_label['axe']
        y0 = t_label['y0']
        y0e = t_label['y0_err']
        vy = t_label['vy']
        vye = t_label['vy_err']
        ay = t_label['ay']
        aye = t_label['aye']
        t0 = t_label['t0']

        t_label['x'] = x0 + vx*(prop_to_time - t0) + 0.5*ax*(prop_to_time - t0)**2
        t_label['y'] = y0 + vy*(prop_to_time - t0) + 0.5*ay*(prop_to_time - t0)**2
        t_label['xe'] = np.sqrt(x0e**2 + (prop_to_time - t0)**2 * vxe**2 + 0.5*(prop_to_time - t0)**2 * axe**2)
        t_label['ye'] = np.sqrt(y0e**2 + (prop_to_time - t0)**2 * vye**2 + 0.5*(prop_to_time - t0)**2 * aye**2)
        t_label['x'].format = '.5f'
        t_label['y'].format = '.5f'
        t_label['xe'].format = '.5f'
        t_label['ye'].format = '.5f'

#    for j in range(len(t_label['xe'])):
#        print (j,t_label['name'][j],t_label['xe'][j],t_label['ye'][j])

    # flip the x axis if flipX is True
    if flipX == True:
        t_label['x0'] = t_label['x0'] * (-1.0)
        t_label['vx'] = t_label['vx'] * (-1.0)
        if prop_to_time != None:
            t_label['x'] = t_label['x'] * (-1.0)

    return t_label




def read_starlist(starlistFile, error=True):
    """
    Read in a starlist file, rename columns with standard names.
    Assumes the starlist is the reference, so we have time as
    t and don't try to propogate positions to a different time.

    Parameter
    ---------
    starlistFile: text file, containing:

        col1: name
        col2: mag
        col3: t
        col4: x (pix)
        col5: y (pix)
        if error==True:

            col6: xerr
            col7: yerr
            col8: SNR
            col9: corr
            col10: N_frames
            col11: flux

        else:

            col6: ? (left as default)
            col7: corr
            col8: N_frames
            col9: ? (left as default)

    error: boolean (default=True)
        If true, assumes starlist has error columns. This significantly
        changes the order of the columns.

    Output
    ------
    starlist astropy table.
    containing: name, m, x, y, xe, ye, t
    """
    t_ref = Table.read(starlistFile, format='ascii', delimiter=r'\s')

    # Check if this already has column names:
    cols = t_ref.colnames

    if cols[0] != 'col1':
        t_ref['name'] = t_ref['name'].astype(str)
        return t_ref

    t_ref.rename_column(cols[0], 'name')
    t_ref['name'] = t_ref['name'].astype(str)
    t_ref.rename_column(cols[1], 'm')
    t_ref.rename_column(cols[2], 't')
    t_ref.rename_column(cols[3], 'x')
    t_ref.rename_column(cols[4], 'y')

    if error==True:
        t_ref.rename_column(cols[5], 'xe')
        t_ref.rename_column(cols[6], 'ye')
        t_ref.rename_column(cols[7], 'snr')
        t_ref.rename_column(cols[8], 'corr')
        t_ref.rename_column(cols[9], 'N_frames')
        t_ref.rename_column(cols[10], 'flux')
    else:
        t_ref.rename_column(cols[5], 'snr')
        t_ref.rename_column(cols[6], 'corr')
        t_ref.rename_column(cols[7], 'N_frames')
        t_ref.rename_column(cols[8], 'flux')

    return t_ref


class StarList(Table):
    """
    A catalog of stars measured in a single image.

    An :class:`astropy.table.Table` whose columns are per-star quantities
    for one starlist: ``name``, ``x``, ``y`` and ``m`` are required, with
    uncertainties and a fitting correlation optional alongside them. The
    epoch the list was taken at lives in ``meta['list_time']``, which is
    what the aligners read when propagating a motion model to this list.

    See :meth:`__init__` for the full set of columns and metadata, and
    :class:`~flystar.startables.StarTable` for the matched, multi-list
    counterpart.
    """

    def __init__(self, *args, **kwargs):
        """
        A StarList is an astropy.Table with star catalog from a single image.

        Required table columns (input as keywords)
        ------------------------------------------
        name : 1D numpy.array with shape = N_stars
            List of names of the stars in the table.

        x : 1D numpy.array with shape = N_stars
            Positions of N_stars in the x dimension.

        y : 1D numpy.array with shape = N_stars
            Positions of N_stars in the y dimension.

        m : 1D numpy.array with shape = N_stars
            Magnitudes of N_stars.

        Optional table columns (input as keywords)
        ------------------------------------------
        xe : 1D numpy.array with shape = N_stars
            Position uncertainties of N_stars in the x dimension.

        ye : 1D numpy.array with shape = N_stars
            Position uncertainties of N_stars in the y dimension.

        me : 1D numpy.array with shape = N_stars
            Magnitude uncertainties of N_stars.

        corr : 1D numpy.array with shape = N_stars
            Fitting correlation of N_stars.

        Optional table meta data
        -------------------------
        list_name : str
            Name of the starlist.

        list_time : int or float
            Time/date of the starlist.
        """
        # Check if the required arguments are present
        arg_req = ('name', 'x', 'y', 'm')

        found_all_required = True

        for arg_test in arg_req:
            if arg_test not in kwargs:
                found_all_required = False

        if not found_all_required:
            # A single positional Table-like argument (another Table/StarList,
            # a dict/OrderedDict of Columns, a list of Columns, etc.) can
            # already carry name/x/y/m even though they're not in kwargs --
            # e.g. astropy's Table.__setstate__ reconstructs a pickled
            # StarList as self.__init__(columns_dict, meta=meta), which is
            # exactly this case. Don't warn then.
            has_required_positionally = False
            if len(args) == 1:
                candidate = args[0]
                if hasattr(candidate, 'colnames'):
                    candidate_names = candidate.colnames
                elif hasattr(candidate, 'keys'):
                    candidate_names = list(candidate.keys())
                elif isinstance(candidate, (list, tuple)) and all(hasattr(c, 'name') for c in candidate):
                    candidate_names = [c.name for c in candidate]
                else:
                    candidate_names = []
                has_required_positionally = all(a in candidate_names for a in arg_req)

            if not has_required_positionally and not any(key in kwargs for key in ['copy', 'names', 'masked']):
                # If it's not making a copy of the StarList or replacing columns or selecting from slices
                err_msg = "The StarList class requires a arguments" + str(arg_req)
                warnings.warn(err_msg, UserWarning)
            super().__init__(*args, **kwargs)
        else:
            # If we have errors, we need them in both dimensions.
            if ('xe' in kwargs) ^ ('ye' in kwargs):
                raise TypeError("The StarList class requires both 'xe' and 'ye' arguments")

            # Figure out the shape
            kwargs['x'] = np.array(kwargs['x'])
            n_stars = kwargs['x'].shape[0]

            # Check if the type and size of the arguments are correct.
            # Name checking: type and shape
            kwargs['name'] = np.array(kwargs['name'])
            if (not isinstance(kwargs['name'], np.ndarray)) or (
                len(kwargs['name']) != n_stars):
                raise TypeError(f"The 'name' argument has to be a numpy array with length {n_stars}, but has type {type(kwargs['name'])} and length {len(kwargs['name'])}")

            # Check all the arrays.
            arg_tab = ('x', 'y', 'm', 'xe', 'ye', 'me', 'corr')

            #print(kwargs)

            for arg_test in arg_tab:
                if arg_test in kwargs:
                    kwargs[arg_test] = np.array(kwargs[arg_test])
                    if kwargs[arg_test].shape != (n_stars,):
                        raise ValueError(f"The '{arg_test:s}' argument has to match the shape of x ({n_stars:d},), but has shape {kwargs[arg_test].shape}")

            # We have to have special handling of meta-data
            meta_tab = ('list_time', 'list_name')
            meta_type = ((float, int), str)
            for mtab, mtype in zip(meta_tab, meta_type):
                if (mtab in kwargs) and (not isinstance(kwargs[mtab], mtype)):
                    raise TypeError(f"The '{mtab:s}' argument has to be a {mtype:s}, but has type {type(kwargs[mtab])}")

            #####
            # Create the starlist
            #####
            super().__init__(
                           (kwargs['name'], kwargs['x'], kwargs['y'], kwargs['m']),
                           names=('name', 'x', 'y', 'm'))
            self.meta = {'n_stars': n_stars}

            for meta_arg in meta_tab:
                if meta_arg in kwargs:
                    self.meta[meta_arg] = kwargs[meta_arg]

            for arg in arg_tab:
                if arg in ['name', 'x', 'y', 'm']:
                    continue
                if arg in kwargs:
                    # 2022-08-25: Need to explicitly add MaskedColumn if data is masked
                    if isinstance(kwargs[arg], MaskedColumn):
                        self.add_column(MaskedColumn(data=kwargs[arg], name=arg))
                    else:
                        self.add_column(Column(data=kwargs[arg], name=arg))

            # Any remaining keyword is treated as an extra column rather than
            # being dropped. A caller building, say, a Linear-model reference
            # list naturally writes
            #     StarList(name=.., x=.., y=.., m=.., vx=.., vy=.., t0=..)
            # and silently discarding vx/vy/t0 loses real data with no error --
            # the resulting list simply has no velocities, which then shows up
            # much later as a reference that refuses to move (see
            # align.MosaicToRef propagation). Extra columns must still be 1D
            # and one entry per star, so a typo'd or wrongly-shaped argument
            # fails loudly here instead of becoming a bogus column.
            reserved = ('meta', 'copy', 'masked', 'names', 'dtype', 'rows',
                        'units', 'descriptions')
            handled = set(arg_req) | set(arg_tab) | set(meta_tab) | set(reserved)
            for arg in kwargs:
                if arg in handled:
                    continue
                value = kwargs[arg]
                # MaskedColumn subclasses np.ma.MaskedArray, so testing the
                # base class keeps a plain np.ma.masked_array's mask too
                # (np.asarray would silently strip it).
                is_masked = isinstance(value, np.ma.MaskedArray)
                col_data = value if is_masked else np.asarray(value)
                if col_data.shape != (n_stars,):
                    raise ValueError(
                        f"The '{arg}' argument has to match the shape of x "
                        f"({n_stars:d},), but has shape {col_data.shape}. "
                        f"StarList treats any unrecognized keyword as an "
                        f"extra column, so this must be a 1D array with one "
                        f"entry per star."
                    )
                if is_masked:
                    self.add_column(MaskedColumn(data=col_data, name=arg))
                else:
                    self.add_column(Column(data=col_data, name=arg))

            # 'meta' is the one reserved keyword worth honoring here: this
            # branch builds the table itself and then overwrites self.meta, so
            # a caller-supplied meta would otherwise vanish too.
            if 'meta' in kwargs and kwargs['meta']:
                self.meta.update(dict(kwargs['meta']))

        return

    @classmethod
    def from_lis_file(cls, filename, error=True, fvu_file=None):
        """
        Read in a starlist file, rename columns with standard names.
        Assumes the starlist is the reference, so we have time as
        t and don't try to propogate positions to a different time.

        Parameter
        ---------
        starlistFile: text file, containing:

            col1: name
            col2: mag (name=m)
            col3: t
            col4: x (pix)
            col5: y (pix)
            if error==True:

                col6: xerr (name=xe)
                col7: yerr (name=ye)
                col8: SNR (name=snr)
                col9: corr
                col10: N_frames
                col11: flux

            else:

                col6: ? (left as default)
                col7: corr
                col8: N_frames
                col9: ? (left as default)

            Note that an 'me' column will be added if error=True set to 1.0 / snr.

        error: boolean (default=True)
            If true, assumes starlist has error columns. This significantly
            changes the order of the columns.

        Output
        ------
        starlists.StarList() object (subclass of Astropy Table).
        """
        t_ref = Table.read(filename, format='ascii', delimiter=r'\s')

        # Check if this already has column names:
        cols = t_ref.colnames

        if cols[0] != 'col1':
            t_ref['name'] = t_ref['name'].astype(str)

            t_ref = cls.from_table(t_ref)
            cols = t_ref.colnames
        else:
            t_ref.rename_column(cols[0], 'name')
            t_ref['name'] = t_ref['name'].astype(str)
            t_ref.rename_column(cols[1], 'm')
            t_ref.rename_column(cols[2], 't')
            t_ref.rename_column(cols[3], 'x')
            t_ref.rename_column(cols[4], 'y')

            if error==True:
                t_ref.rename_column(cols[5], 'xe')
                t_ref.rename_column(cols[6], 'ye')
                t_ref.rename_column(cols[7], 'snr')
                t_ref.rename_column(cols[8], 'corr')
                t_ref.rename_column(cols[9], 'N_frames')
                t_ref.rename_column(cols[10], 'flux')
            else:
                t_ref.rename_column(cols[5], 'snr')
                t_ref.rename_column(cols[6], 'corr')
                t_ref.rename_column(cols[7], 'N_frames')
                t_ref.rename_column(cols[8], 'flux')

        if ('me' not in cols) and ('snr' in cols) and (error == True):
            t_ref['me'] = 1.0 / t_ref['snr']

        if fvu_file is not None:
            t_fvu = Table.read(fvu_file, format='ascii.no_header')
            t_fvu.rename_column('col1', 'sqrt_fvu')
            t_fvu.add_column(t_fvu['sqrt_fvu']**2, name='fvu')

            if len(t_fvu) != len(t_ref):
                msg = 'Star list and metric list have different lengths.\n'
                msg += '\t len(stars) = {0:d}\n'
                msg += '\t len(fvu) = {1:d}\n'

                raise RuntimeError(msg.format(len(t_ref), len(t_fvu)))

            t_ref = astropy.table.hstack([t_ref, t_fvu])

        return cls.from_table(t_ref)

    def to_lis_file(self, filename):
        _out = open(filename, 'w')

        hdr = '{name:13s}  {mag:>6s}  {year:>8s}  '
        hdr += '{x:>9s}  {y:>9s}  {xe:>9s}  {ye:>9s}  '
        hdr += '{snr:>20s}  {corr:>6s}  {nimg:>8s}  {flux:>20s}\n'

        _out.write(hdr.format(name='# name', mag='m', year='t',
                              x='x', y='y', xe='xe', ye='ye',
                              snr='snr', corr='corr', nimg='N_frames', flux='flux'))


        fmt = '{name:13s}  {mag:6.3f}  {year:8.3f}  '
        fmt += '{x:9.3f}  {y:9.3f}  {xe:9.3f}  {ye:9.3f}  '
        fmt += '{snr:20.4f}  {corr:6.2f}  {nimg:8d}  {flux:20.0f}\n'

        for ss in range(len(self)):
            _out.write(fmt.format(name=self['name'][ss], mag=self['m'][ss], year=self['t'][ss],
                                  x=self['x'][ss], y=self['y'][ss], xe=self['xe'][ss], ye=self['ye'][ss],
                                  snr=self['snr'][ss], corr=self['corr'][ss], nimg=self['N_frames'][ss],
                                  flux=self['flux'][ss]))

        _out.close()

        return


    @classmethod
    def from_table(cls, table):
        """
        Make a StarList from an astropy.table.Table object. Note that the input table
        must have the columns ['name', 'x', 'y', 'm']. All other columns and meta data
        will be added to the new StarList object that is returned.
        """
        starlist = cls(name=table['name'], x=table['x'], y=table['y'], m=table['m'], meta=table.meta)

        for col in table.colnames:
            if col in ['name', 'x', 'y', 'm']:
                continue
            else:
                starlist.add_column(table[col])

        return starlist

    def fubar(self):
        print('This is in StarList')
        return

    def restrict_by_value(self, **kwargs):
        """
        Restrict a table to any min/max range of column values. For instance,
        to restrict to only stars between 10 <= m <= 15, use:

        starlist.restrict_by_value(m_min=10, m_max=15)

        where 'm' was the column name.

        This function acts on self, so the rows are removed
        forever.
        """
        # Loop through all conditions and build up
        # an array of indicies of rows to remove.
        remove_flag = np.zeros(len(self), dtype=bool)

        for key, value in kwargs.items():
            if value is not None:
                # Get the name of the column to act on and
                # whether the condition is min or max.
                key_split = key.split('_')

                # Support column names such as x_0.
                col = '_'.join(key_split[:-1])

                if key_split[-1] == 'min':
                    remove_flag = np.logical_or(remove_flag, self[col] <= value)

                if key_split[-1] == 'max':
                    remove_flag = np.logical_or(remove_flag, self[col] >= value)

        rem_idx = np.where(remove_flag == True)[0]

        self.remove_rows(rem_idx)

        return

    def transform_xym(self, trans):
        """
        Apply a transformation (instance of flystar.transforms.Transform2D)
        to the x, y, m, xe, ye, me columns.

        Note that this case will handle trans == None (nothing is done).
        """

        self.transform_xy(trans)
        self.transform_m(trans)

        return

    def transform_xy(self, trans):
        """
        Apply a transformation (instance of flystar.transforms.Transform2D)
        to the x, y, xe, ye columns.

        Note that this case will handle trans == None (nothing is done).
        """
        if trans == None:
            return

        x_T, y_T = trans.evaluate(self['x'], self['y'])
        self['x'] = x_T
        self['y'] = y_T

        if 'xe' in self.colnames:
            xe_T, ye_T = trans.evaluate_error(self['x'], self['y'], self['xe'], self['ye'])
            self['xe'] = xe_T
            self['ye'] = ye_T

        return

    def transform_m(self, trans):
        """
        Apply a transformation (instance of flystar.transforms.Transform2D)
        to the m and me column.

        Note that this case will handle trans == None (nothing is done).
        """
        if trans == None:
            return

        m_T = trans.evaluate_mag(self['m'])
        self['m'] = m_T

        if 'me' in self.colnames:
            me_T = trans.evaluate_magerror(self['m'], self['me'])
            self['me'] = me_T

        return



def write_region(x, y, save_path, frame='image', colors='magenta', shape='circle', shape_properties={'radius': 10}):
    """
    Write a DS9 region file with the given x, y coordinates.

    Parameters
    ----------
    x: 1D numpy.array
        X coordinates of the stars to write to the region file.
    y: 1D numpy.array
        Y coordinates of the stars to write to the region file.
    frame: str, optional
        Frame of reference for the coordinates. Default is 'image'. Other options include 'fk5', 'icrs', 'galactic', 'wcs', etc.
        See https://ds9.si.edu/doc/ref/region.html for more details.
    save_path: str
        Path to the file where the region file will be saved.
    colors: str or list of str, optional
        Color(s) of the regions. If a single string is given, all regions will be that color.
        If a list of strings is given, it must have the same length as x and y, by default 'magenta'.
    shape: str, optional
        Shape of the regions. Default is 'circle'. Other options include 'box', 'ellipse', etc.
    shape_properties: dict, optional
        Dictionary of properties for the shape. For example, for circles, you can specify {'radius': 10}.
        For boxes, you can specify {'width': 20, 'height': 10}.

    Output
    ------
    A DS9 region file will be created at the specified save_path, by default {'radius': 10}.
    """
    if isinstance(colors, str):
        colors = [colors] * len(x)

    if shape == 'circle':
        radius = shape_properties.get('radius', 1)
        write_format = f'circle {{x}} {{y}} {radius} # color={{color}}\n'
    elif shape == 'box':
        width = shape_properties.get('width', 3)
        height = shape_properties.get('height', 3)
        angle = shape_properties.get('angle', 0)
        write_format = f'box {{x}} {{y}} {width} {height} {angle} # color={{color}}\n'
    elif shape == 'ellipse':
        semimajor = shape_properties.get('semi-major', 6)
        semiminor = shape_properties.get('semi-minor', 3)
        angle = shape_properties.get('angle', 0)
        write_format = f'ellipse {{x}} {{y}} {semimajor} {semiminor} {angle} # color={{color}}\n'
    elif shape == 'point':
        point = shape_properties.get('point', 'circle')
        size = shape_properties.get('size', 3)
        write_format = f'point {{x}} {{y}} # point={point} {size} color={{color}}\n'
    else:
        raise ValueError(f"Unsupported shape: {shape}")

    with open(save_path, 'w') as f:
        f.write('# Region file format: DS9 version 4.1\n')
        f.write('global color=green dashlist=8 3 width=1 font="helvetica 10 normal" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1\n')
        f.write(f'{frame}\n')
        for i in range(len(x)):
            f.write(write_format.format(x=x[i], y=y[i], color=colors[i]))

    return

def write_starlist(list, outfile):

    formats = {'name': '%-13s',
               'm': '%8.4f',
               'year': '%10.3f',
               'x': '%15.7f',
               'y': '%15.7f',
               'xe': '%15.7f',
               'ye': '%15.7f',
                      'snr': '%10.4f',
               'corr': '%5.2f',
               'nimg': '%3i',
                      'flux': '%10.1f'}


    new_name_hdr = '#name        '
    list.rename_column('name', new_name_hdr)
    formats[new_name_hdr] = '%-13s'
    list.write(outfile, format='ascii.fixed_width', formats=formats, delimiter='', bookend=False)
    list.rename_column(new_name_hdr, 'name')

    return outfile

