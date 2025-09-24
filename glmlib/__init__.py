import numpy as np
import xarray as xr

from matplotlib import path
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, LogNorm

import cartopy.crs as ccrs

from scipy.spatial import distance
import pyproj as proj4

from lmatools.grid.fixed import get_GOESR_coordsys
from lmatools.coordinateSystems import MapProjection

from glmtools.grid.clipping import vectorized_poly_area
from glmtools.io.imagery import get_goes_imager_proj
from glmtools.io.ccd import load_pixel_corner_lookup, quads_from_corner_lookup
from glmtools.io import mimic_lma
from glmtools.io.glm import GLMDataset, get_lutevents

from glmlib.concat import concat_1d_dims
from glmgeometry import event_corners_to_lla

import pkg_resources
resource_package = mimic_lma.__name__  # Could be any module/package name
resource_path = '/'.join(('G16_corner_lut_fixedgrid.pickle',))
corner_pickle = pkg_resources.resource_filename(resource_package, resource_path)

x_lut, y_lut, corner_lut = load_pixel_corner_lookup(corner_pickle)
# Convert from microradians to radians
x_lut = x_lut * 1.0e-6
y_lut = y_lut * 1.0e-6
corner_lut = corner_lut*1e-6
# ---

geodetic = proj4.Geod(ellps='GRS80')

def combine_glm_l2(filenames):
    scalar_dim = 'segment'
    datasets=[]
    for fn in filenames:
        glm = GLMDataset(fn)
        ds = glm.dataset
        datasets.append(ds)
    combo = concat_1d_dims(datasets, stack_scalars=scalar_dim)

    # most scalar vars are simple metadata, assumed constant across files,
    # so we can just choose one of them. however, for some of them we want
    # to sum instead of select one.
    sum_scalars = ['event_count', 'group_count', 'flash_count']
    avg_scalars = ['percent_navigated_L1b_events', 'percent_uncorrectable_L0_errors']
    all_but_scalars = set(combo.dims)
    all_but_scalars.remove(scalar_dim)
    scalar_dataset = combo.drop_dims(all_but_scalars)
    scalar_vars = list(scalar_dataset.variables.keys())
    for var in scalar_vars:
        if var in sum_scalars:
            calc = combo[var].sum()
        elif var in avg_scalars:
            calc = combo[var].mean()
        else:
            calc = combo[var][0]
        combo[var] = calc
    
    # dimensions with length 2, that turn into dimensions with size 2*n_files 
    # these bounds are assumed sequential / in order so just take the first and last.
    combo = combo[{'number_of_wavelength_bounds':[0, -1], 
                   'number_of_time_bounds':[0, -1],
                   'number_of_field_of_view_bounds':[0, -1]}]
    
    # for some reason, this, in addition to other scalars like event_count
    # are being replicated along the number_of_wavelength_bounds dimension.
    # That doesn't make sense. This is a rough fix for product_time.
#     combo['product_time'] = xr.DataArray(combo.product_time[0], dims=None)
    return combo

def get_glm_proj(glm):
    proj_var = get_goes_imager_proj(glm.nominal_satellite_subpoint_lon.data)
    globe = ccrs.Globe(semimajor_axis=proj_var.semi_major_axis, semiminor_axis=proj_var.semi_minor_axis)
    proj = ccrs.Geostationary(central_longitude=proj_var.longitude_of_projection_origin,
                              satellite_height=proj_var.perspective_point_height, globe=globe)
    return proj_var, proj


 

def greatcirc(a, b):
    """
    Calculate the great circle distance between two points
    on the earth (specified in decimal degrees).
    a and b are (lon, lat tuples)

    All args must be of equal length.
    """
#     lons = a[0], b[0]
#     lats = a[1], b[1]
    aTobAz, bToaAz, dist = geodetic.inv(a[0], a[1], b[0], b[1])
    return dist

def glm_event_areas(glm, x_var='lutevent_corner_x', y_var='lutevent_corner_y'):
    """ Arguments:     
    glm: GLM dataset (xarray)
    x_var, y_var: names of the fixed grid corner point data in the GLM dataset
    
    Returns:
    Area of the GLM events in km^2, using a Lambert Azimuthal Equal Area projection"""
    # Operate on all N polygons with M vertices, where x and y both have shape N, M

    x, y = glm[x_var], glm[y_var]
    # shape of x, y are (n_events, 4 corners)
    
    
    geofixcs, grs80lla = get_GOESR_coordsys(glm.nominal_satellite_subpoint_lon.data)
    
    ECEFX,ECEFY,ECEFZ = geofixcs.toECEF(x.data, y.data, np.zeros_like(y.data))
    lon, lat, alt_foo = grs80lla.fromECEF(ECEFX,ECEFY,ECEFZ)
    
    ctr_lon, ctr_lat = lon.mean(), lat.mean()
    mapcs = MapProjection(projection='laea', ctrLon=ctr_lon, ctrLat=ctr_lat, ellipse='GRS80', lon_0=ctr_lon, lat_0=ctr_lat)
    mapx, mapy, mapz = mapcs.fromECEF(ECEFX,ECEFY,ECEFZ)
    mapx.shape = x.shape
    mapy.shape = y.shape
    
    lonxctr = np.mean(lon, axis=1)
    latyctr = np.mean(lat, axis=1)
    gcdist_matrix = distance.pdist(np.vstack((lonxctr, latyctr)).T, greatcirc)

    
    mapxctr = np.mean(mapx, axis=1)
    mapyctr = np.mean(mapy, axis=1)
    dist_matrix = distance.pdist(np.vstack((mapxctr, mapyctr)).T)

    #     print("Distance matrix shape is", dist_matrix.shape)
#     max_dist = dist_matrix.max()
    max_dist = gcdist_matrix.max()
    
    areas = vectorized_poly_area(mapx/1000.0, mapy/1000.0)
    
    return xr.DataArray(areas, dims=[x.dims[0]]), max_dist

    # Convert to lon, lat
        

def consolidate_events(glm):

    glm = get_lutevents(glm, scale_factor=56e-6)

    event_polys = quads_from_corner_lookup(x_lut, y_lut, corner_lut,
        glm.lutevent_x, glm.lutevent_y, inflate=1.06)
    # event_polys.shape is (n_events, 4 corners, 2 coords)
    glm['lutevent_corner_x'] = xr.DataArray(event_polys[:,:,0], dims=['lutevent_id', 'number_of_corners'])
    glm['lutevent_corner_y'] = xr.DataArray(event_polys[:,:,1], dims=['lutevent_id', 'number_of_corners'])
    return glm


def plot_glm_events(glm, ax, vmin=1e-6, vmax=1e-2, lasso=None, projection='latlon', 
                    cmap='pink', edgecolor='none', alpha=1.0):
    """ lasso is an Mx2 array of fixed grid coords."""
    proj_var, proj = get_glm_proj(glm)
    
    glm = consolidate_events(glm)

    if lasso is not None:
        fig2=plt.figure(figsize=(10,10))
        ax2=fig2.add_subplot(111)
        # Find the area of the events, and plot the centroids of the subset of events of interest
        ev_area, max_dist = glm_event_areas(glm)
        print("Event area min/max are (km^2)", ev_area.min().data, ev_area.max().data)
        area_norm = Normalize(vmin=75, vmax=95)
        evctr_x = glm['lutevent_x'].data
        evctr_y = glm['lutevent_y'].data
        ctr_xys = np.vstack((evctr_x.data, evctr_y.data)).T
#         print(ctr_xys)
#         print(lasso)
        p = path.Path(lasso)
        in_poly_mask = (p.contains_points(ctr_xys) == 1)
        ev_area_lasso = ev_area[{'lutevent_id':in_poly_mask}]
#         print(evctr_x[in_poly_mask], evctr_y[in_poly_mask])
        sc=ax2.scatter(evctr_x[in_poly_mask], evctr_y[in_poly_mask], c=ev_area_lasso, norm=area_norm,
                   marker='s', s=16, edgecolor='', zorder=99)
        plt.colorbar(sc, ax=ax2)
        ax2.set_title("Total area is {0:7.1f} in {1} pixels\nwith max separation {2} km".format(
            ev_area_lasso.sum().data, in_poly_mask.sum(), max_dist/1.0e3)
            )


    evrad = glm.lutevent_energy
#     norm = Normalize(vmin=vmin, vmax=vmax/4)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    N_ev = evrad.shape[0]
    if projection=='geostationary':
        cx = glm.lutevent_corner_x
        cy = glm.lutevent_corner_y
    #     print(cx.min(), cx.max(), cy.min(), cy.max())
        x = cx * proj_var.perspective_point_height
        y = cy * proj_var.perspective_point_height
    else:
        # lon, lat
        x, y = event_corners_to_lla(glm, glm.nominal_satellite_subpoint_lon.data + 0.2, ltgellipsever=1)
        print(np.nanmin(x), np.nanmax(x))
    
#     glm_xlim = -.3*proj_var.perspective_point_height, .3*proj_var.perspective_point_height
#     glm_ylim = glm_xlim
#     glm_xlim = x.min(), x.max()
#     glm_ylim = y.min(), y.max()
#     ax.set_xlim(glm_xlim)
#     ax.set_ylim(glm_ylim)
#     print(glm_xlim, glm_ylim)

#     Use a masked array instead of messing with colormap to get transparency
#     glm = np.ma.array(glm, mask=(glm == 0))
#     glm_alpha = .5 + glm_norm(glm)*0.5
    poly_verts = [np.vstack((x[i,:], y[i,:])).T for i in range(N_ev)]
#     for pv in poly_verts: print(pv)
    patches = [Polygon(pv, True, axes=ax) for pv in poly_verts] 

#     glm_cmap = 'afmhot'
#     glm_cmap = 'YlOrBr_r'
    
    p = PatchCollection(patches, cmap=cmap, norm=norm,
                        edgecolor=edgecolor, zorder=5, alpha=alpha)
    p.set_array(evrad.data[0:N_ev])
#     p.set_array(ev_area.data[0:N_ev])
    ax.add_collection(p)
    return proj, p

