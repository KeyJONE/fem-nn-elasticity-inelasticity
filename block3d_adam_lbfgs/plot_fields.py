"""PNG-only quarter views of recovered FULL-model nodal fields.

The result comparison uses one shared FEM colorbar per column. The error
comparison has separate FEM and absolute-error scales. Geometry uses NFEM-EP
displacement x1 for both rows. This module is imported only when plotting.
"""
from pathlib import Path
import math
import os

import numpy as np

FIELDS = ('Ux', 'Uy', 'Uz', 'Mises', 'PEEQ')
LABELS = (r'$U_x$ (m)', r'$U_y$ (m)', r'$U_z$ (m)',
          r'$\bar{\sigma}$ (kPa)', r'$\bar{\epsilon}^{p}$')


def _surface(data):
    import pyvista as pv
    ni, ci = data['quarter_nodes_indices'], data['quarter_cells_indices']
    index = np.full(len(data['points']), -1, dtype=np.int64)
    index[ni] = np.arange(len(ni))
    cells = index[data['cells'][ci]]
    if np.any(cells < 0):
        raise ValueError('Quarter connectivity refers to an excluded node')
    points = data['points'][ni] + data['u_nn'][ni]
    packed = np.column_stack((np.full(len(cells), 8), cells)).ravel()
    grid = pv.UnstructuredGrid(packed, np.full(len(cells), 12, dtype=np.uint8), points)
    for j, field in enumerate(FIELDS):
        grid.point_data[field+'_FEM'] = data['fields_abaqus_display'][ni, j]
        grid.point_data[field+'_NFEM_EP'] = data['fields_nn_display'][ni, j]
        grid.point_data[field+'_error'] = data['errors_raw'][ni, j]
    return grid.extract_surface(algorithm='dataset_surface').compute_normals(
        auto_orient_normals=True, split_vertices=False)


def _render(surface, scalar, clim, cmap):
    import pyvista as pv
    plotter = pv.Plotter(off_screen=True, notebook=False, window_size=(850, 1000))
    try:
        plotter.set_background('white')
        plotter.add_mesh(surface, scalars=scalar, preference='point', cmap=cmap,
                         clim=clim, show_scalar_bar=False, smooth_shading=False,
                         interpolate_before_map=True, show_edges=False,
                         ambient=.55, diffuse=.45, specular=0., copy_mesh=True)
        center = np.array([1., 1., 2.5])
        plotter.camera_position = [center+5*np.array([1.8,2.8,1.8]), center, (0.,0.,1.)]
        plotter.enable_parallel_projection()
        plotter.reset_camera()
        plotter.camera.zoom(1.03)
        plotter.show(interactive=False, auto_close=False)
        picture = plotter.screenshot(return_img=True)
        yy, xx = np.nonzero(np.any(picture[:,:,:3] < 249, axis=2))
        if not len(xx):
            raise RuntimeError('Rendering produced a blank image')
        pad = 14
        return picture[max(0,yy.min()-pad):min(picture.shape[0],yy.max()+pad+1),
                       max(0,xx.min()-pad):min(picture.shape[1],xx.max()+pad+1)]
    finally:
        plotter.close()


def _limits(values, zero_min=False):
    low = 0. if zero_min else float(np.min(values))
    high = float(np.max(values))
    if high <= low:
        high = low + max(abs(low)*1e-6, 1e-12)
    return low, high


def _colorbar(fig, position, clim, cmap, above):
    from matplotlib import colors, cm, ticker
    ax = fig.add_axes(position)
    bar = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(*clim), cmap=cmap),
                      cax=ax, orientation='horizontal')
    bar.set_ticks(np.linspace(*clim, 3))
    magnitude = max(abs(clim[0]), abs(clim[1]))
    exponent = int(math.floor(math.log10(magnitude))) if magnitude else 0
    if not (magnitude < .01 or magnitude >= 1e4):
        exponent = 0
    factor = 10.**exponent

    def format_tick(value, _):
        value /= factor
        return '0' if abs(value) < 1e-10 else '{:.3g}'.format(value)

    bar.ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_tick))
    bar.ax.xaxis.set_ticks_position('top' if above else 'bottom')
    bar.ax.tick_params(labelsize=18, length=4, pad=8)
    bar.outline.set_visible(False)
    if exponent:
        ax.text(1.03, .5, r'$\times10^{%d}$' % exponent, transform=ax.transAxes,
                ha='left', va='center', fontsize=15)


def _compose(panels, step, kind):
    from matplotlib import pyplot as plt
    fig = plt.figure(figsize=(23.5, 10.6), facecolor='white')
    is_error = kind == 'absolute_error'
    column_width = .19
    for j, panel in enumerate(panels):
        left = .025 + j*column_width
        lower = panel['error_image'] if is_error else panel['prediction_image']
        for y, picture in ((.492,panel['reference_image']),(.137,lower)):
            ax = fig.add_axes([left,y,column_width,.330])
            ax.imshow(picture)
            ax.set_axis_off()
        bar_left, bar_width = left+column_width*.12, column_width*.69
        _colorbar(fig, [bar_left,.851,bar_width,.017], panel['reference_limits'], 'jet', True)
        if is_error:
            _colorbar(fig, [bar_left,.108,bar_width,.017], panel['error_limits'], 'Greys', False)
        fig.text(left+column_width/2, .027 if is_error else .075,
                 'Step %d, '%step+LABELS[j], ha='center', va='bottom', fontsize=23)
    header = ('Abaqus FEM (upper)  |  Absolute NFEM-EP error (lower, white-to-black)'
              if is_error else 'Abaqus FEM (upper)  |  NFEM-EP (lower)  |  Shared color scales')
    fig.text(.035,.975,header+'  |  NFEM-EP deformation x1',
             ha='left',va='top',fontsize=18,color='.15')
    fig.text(.035,.932,
             'Full-model solution, quarter cut: x, y = [0, 2] m; z = [0, 5] m  |  Step %d'%step,
             ha='left',va='top',fontsize=13.5,color='.30')
    # Ten image panels plus five shared bars, or ten separate bars for errors.
    assert len(fig.axes) == (20 if is_error else 15)
    return fig


def render_comparisons(data, output_dir, step, dpi=300):
    """Save the two required PNGs; no SVG, VTU, or intermediate data export."""
    if int(dpi) <= 0:
        raise ValueError('dpi must be positive')
    os.environ.setdefault('MPLBACKEND','Agg')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    surface = _surface(data)
    ni = data['quarter_nodes_indices']
    panels=[]
    for j,field in enumerate(FIELDS):
        ref_limits = _limits(data['fields_abaqus_display'][ni,j],zero_min=j>=3)
        error_limits = _limits(data['errors_raw'][ni,j],zero_min=True)
        panels.append(dict(reference_limits=ref_limits,error_limits=error_limits,
            reference_image=_render(surface,field+'_FEM',ref_limits,'jet'),
            prediction_image=_render(surface,field+'_NFEM_EP',ref_limits,'jet'),
            error_image=_render(surface,field+'_error',error_limits,'Greys')))
    destination = Path(output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    paths={}
    for kind in ('result_comparison','absolute_error'):
        fig=_compose(panels,step,kind)
        path=destination/(kind+'.png')
        temporary=path.with_suffix('.png.tmp')
        try:
            fig.savefig(temporary,format='png',dpi=dpi,
                metadata={'Description':'Full-model recovered nodal fields; quarter view; '
                          'display negatives clipped only; raw absolute errors; NFEM-EP displacement x1.'})
            os.replace(temporary,path)
        finally:
            plt.close(fig)
        paths[kind]=path
    return paths
