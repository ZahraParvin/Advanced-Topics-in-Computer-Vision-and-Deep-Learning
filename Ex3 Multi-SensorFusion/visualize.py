
import open3d as o3d
#import cv2 as cv
import numpy as np

def dilation(src, dilatation_size=3):
    dilation_shape = cv.MORPH_RECT
    element = cv.getStructuringElement(dilation_shape, (2 * dilatation_size + 1, 2 * dilatation_size + 1),
                                       (dilatation_size, dilatation_size))
    return cv.dilate(src, element)

def visualize2d(colorized_depth, title):
    import matplotlib.pyplot as pp
    # output = dilation(colorized_depth)
    output = colorized_depth
    pp.rcParams["figure.figsize"] = (output.shape[1] / 100, output.shape[0] / 100)
    pp.title(title)
    pp.gca().set_axis_off()
    pp.margins(0, 0)
    pp.gca().xaxis.set_major_locator(pp.NullLocator())
    pp.gca().yaxis.set_major_locator(pp.NullLocator())

    pp.imshow(output)
    pp.show()

def visualize3d(positions, path_to_save):
    assert positions.shape[-1]  == 3 or positions.shape[-1]  == 6, "shape of positions is either concatenated with colors (6 channels) or without colors (3 channels) "
    pcd_global_1 = o3d.geometry.PointCloud()
    pcd_global_1.points = o3d.utility.Vector3dVector(positions[: ,:3])
    if positions.shape[-1]==6:
        pcd_global_1.colors = o3d.utility.Vector3dVector(positions[: ,3:])
    elif positions.shape[-1]==3:
        colors = np.zeros_like(positions)
        colors[:,-1] = 1.
        pcd_global_1.colors = o3d.utility.Vector3dVector(colors)
    else:
        raise NotImplementedError("It can not be visualized correctly")

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=1.0, origin=[0.0, 0.0, 0.0]
    )

    vis = o3d.visualization.Visualizer()
    # set window title
    vis.create_window()
    vis.add_geometry(pcd_global_1)
    vis.add_geometry(coordinate_frame)
    vis.get_render_option().background_color = [1, 1, 1]

    ctr = vis.get_view_control()
    ctr.set_zoom(0.1)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(path_to_save)
    vis.run()
    #
    # Render and save to file


    # Save the rendered view to an image file
    vis.destroy_window()


def visualize_attentions(pos1, att_output, path_to_save):
    pcd_global_1 = o3d.geometry.PointCloud()
    pcd_global_1.points = o3d.utility.Vector3dVector(pos1)
    pcd_global_1.colors = o3d.utility.Vector3dVector(att_output)

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=1.0, origin=[0.0, 0.0, 0.0]
    )
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd_global_1)
    vis.add_geometry(coordinate_frame)
    vis.get_render_option().background_color = [1, 1, 1]

    ctr = vis.get_view_control()
    ctr.set_zoom(0.3)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(path_to_save)

    vis.run()
    vis.destroy_window()