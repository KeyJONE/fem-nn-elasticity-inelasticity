"""
@author: Zilong Zhang
2026.08.27
Read data from ABAQUS
Only applicable for C3D8 or C3D4
"""

import torch
import numpy as np
# PyVista is only needed by the optional, commented visualization below.


def setup_domain( file , BoundingBox ):
    nodes , EleConn = [] , []
    cell_type = None
    node_per_cell = None
    readNode = False
    readEle = False
    with open( file + '.inp','r') as fp:
        for cnt, line in enumerate(fp):
            if ( '*Node' in line ):
                readNode = True
                continue
            if ( '*Element' in line ):
                readNode = False
                readEle = True
                continue
            if ('*' in line and readEle ):
                break
            if readNode:
                tmp = line.replace('\n','').split(',')[1:]
                _ = []
                for t in tmp:
                    _.append( float(t) )
                nodes.append(_)
            if readEle:
                tmp = line.replace('\n','').split(',')[1:]
                _ = []
                for t in tmp:
                    _.append( int(t) - 1 ) # Store 0-based indices in element connectivity
                if len(_) == 8:
                    current_cell_type = 12
                    current_node_per_cell = 8
                elif len(_) == 4:
                    current_cell_type = 10
                    current_node_per_cell = 4
                else:
                    raise ValueError(
                        'Cell type not recognized in ' + file + '.inp' )
                if ( cell_type is not None and
                     current_cell_type != cell_type ):
                    raise ValueError(
                        'Mixed element types are not supported in ' +
                        file + '.inp' )
                cell_type = current_cell_type
                node_per_cell = current_node_per_cell
                EleConn.append(_)
    nodes , EleConn = np.array(nodes) , np.array(EleConn)

    if len(nodes) == 0 or len(EleConn) == 0 or cell_type is None:
        raise ValueError( 'No supported nodes/elements found in ' + file + '.inp' )

    domain           = {}
    domain['Nodes'] = torch.from_numpy(nodes)#.float()
    domain['EleConn']     = torch.from_numpy(EleConn).long()
    domain['nE']     = len(EleConn)
    domain['nN']     = len(nodes)
    domain['BB']     = BoundingBox
    # Element metadata must cross the module boundary explicitly.  Defining it
    # as a global in this reader does not define it in the importing module.
    domain['CellType'] = cell_type
    domain['NodePerCell'] = node_per_cell

    if cell_type == 12:
        print('Found Hex mesh!')
    else:
        print('Found linear Tet mesh!')

    # # Plot domain by PyVista/VTK
    # cells = np.concatenate( [ np.ones([len(EleConn),1], dtype=np.int32)*node_per_cell , EleConn ] , axis = 1 ).ravel()
    # celltypes = np.empty(domain['nE'], dtype=np.uint8)
    # celltypes[:] = cell_type
    # grid = pv.UnstructuredGrid(cells, celltypes, nodes)
    #
    # # Use the actual mesh coordinates so the displayed dimensions remain
    # # correct when a new mesh is loaded.
    # coord_min = np.min(nodes, axis=0)
    # coord_max = np.max(nodes, axis=0)
    # lengths = coord_max - coord_min
    # dimension_text = (
    #     'Mesh dimensions\n'
    #     'Lx = {:.6g}\nLy = {:.6g}\nLz = {:.6g}'.format(
    #         lengths[0], lengths[1], lengths[2]))
    #
    # plotter = pv.Plotter()
    # plotter.add_mesh(grid, show_edges=True)
    # plotter.show_bounds(
    #     bounds=grid.bounds, grid='back', location='outer', all_edges=True,
    #     xtitle='X', ytitle='Y', ztitle='Z')
    # plotter.add_text(dimension_text, position='upper_left', font_size=12)
    # plotter.show()
    # exit()

    return domain
