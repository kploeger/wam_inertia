import numpy as np
import transformations as trafos
import tf

"""
https://web.barrett.com/support/WAM_Documentation/WAM_InertialSpecifications_AC-02.pdf
"""

frame_names = ['frame_0', 'frame_1', 'frame_2', 'frame_3', 'frame_4_4dof_forearm']  # 4-dof wam

barrett_doc = {
    'frame_0': {                    # (page 10)
        'mass': 9.97059584,
        'center_of_mass': {
            'X':-0.02017671,
            'Y':-0.26604706,
            'Z':-0.14071720},

        'principal_moments': {
            'Px': 0.08709498,
            'Py': 0.13911978,
            'Pz': 0.18350061},
        'principal_axis': {
            'Ix': [ 0.76322870, 0.06181662, 0.64316457],
            'Iy': [ 0.63992455, 0.06528985,-0.76565906],
            'Iz': [-0.08932258, 0.99594977, 0.01027312]},
        'tensor_at_mass': [[0.10916849, 0.00640270, 0.02557874],
                           [0.00640270, 0.18294303, 0.00161433],
                           [0.02557874, 0.00161433, 0.11760385]],
        'tensor_at_origin': [[1.01232865, 0.05992441, 0.05388736],
                             [0.05992441, 0.38443311, 0.37488748],
                             [0.05388736, 0.37488748, 0.82739198]]
    },
    'frame_1': {                    # (page 12)
        'mass': 10.76768767,
        'center_of_mass': {
            'X':-0.00443422,
            'Y': 0.12189039,
            'Z':-0.00066489},
        'principal_moments': {
            'Px': 0.09044192,
            'Py': 0.11309685,
            'Pz': 0.13508855},
        'principal_axis': {
            'Ix': [-0.00426551, 0.03039667, 0.99952881],
            'Iy': [ 0.09711514,-0.99480057, 0.03066732],
            'Iz': [ 0.99526401, 0.09720020, 0.00129136]},
        'tensor_at_mass': [[ 0.13488033,-0.00213041,-0.00012485],
                           [-0.00213041, 0.11328369, 0.00068555],
                           [-0.00012485, 0.00068555, 0.09046330]],
        'tensor_at_origin': [[ 0.29486350,-0.00795023,-0.00009311],
                             [-0.00795023, 0.11350017,-0.00018711],
                             [-0.00009311,-0.00018711, 0.25065343]]
    },
    'frame_2': {                    # (page 14)
        'mass': 3.87493756,
        'center_of_mass': {
            'X':-0.00236983,
            'Y': 0.03105614,
            'Z': 0.01542114},
        'principal_moments': {
            'Px': 0.01264653,
            'Py': 0.01671014,
            'Pz': 0.02142072},
        'principal_axis': {
            'Ix': [ 0.02489348, 0.85040060,-0.52554651],
            'Iy': [ 0.03478932, 0.52465407, 0.85060438],
            'Iz': [ 0.99908459,-0.03945791,-0.01652439]},
        'tensor_at_mass': [[ 0.02140958, 0.00027172, 0.00002461],
                           [ 0.00027172, 0.01377875,-0.00181920],
                           [ 0.00002461,-0.00181920, 0.01558906]],
        'tensor_at_origin': [[ 0.02606840,-0.00001346,-0.00011701],
                             [-0.00001346, 0.01472202, 0.00003659],
                             [-0.00011701, 0.00003659, 0.01934814]]
    },
    'frame_3': {                    # (page 16)
        'mass': 1.80228141,
        'center_of_mass': {
            'X':-0.03825858,
            'Y': 0.20750770,
            'Z': 0.00003309},
        'principal_moments': {
            'Px': 0.00313419,
            'Py': 0.05922120,
            'Pz': 0.05927132},
        'principal_axis': {
            'Ix': [-0.04454796, 0.99900720,-0.00032038],
            'Iy': [-0.99019562,-0.04419753,-0.13251116],
            'Iz': [-0.13239376,-0.00558587, 0.99118146]},
        'tensor_at_mass': [[ 0.05911077,-0.00249612, 0.00000738],
                           [-0.00249612, 0.00324550,-0.00001767],
                           [ 0.00000738,-0.00001767, 0.05927043]],
        'tensor_at_origin': [[ 0.13671601,-0.01680434, 0.00000510],
                             [-0.01680434, 0.00588354,-0.00000530],
                             [ 0.00000510,-0.00000530, 0.13951371]]
    },
    'frame_4_4dof_forearm': {                    # (page 20)
        'mass': 1.06513649,
        'center_of_mass': {
            'X': 0.01095471,
            'Y':-0.00002567,
            'Z': 0.14053900},
        'principal_moments': {
            'Px': 0.00181989,
            'Py': 0.01864102,
            'Pz': 0.01891661},
        'principal_axis': {
            'Ix': [-0.09607878, 0.00028769, 0.99537369],
            'Iy': [ 0.99532720, 0.00969733, 0.09607148],
            'Iz': [-0.00962483, 0.99995294,-0.00121806]},
        'tensor_at_mass': [[ 0.01848577, 0.00000219,-0.00160868],
                           [ 0.00000219, 0.01891658, 0.00000515],
                           [-0.00160868, 0.00000515, 0.00197517]],
        'tensor_at_origin': [[ 0.03952350, 0.00000189, 0.00003117],
                             [ 0.00000189, 0.04008214, 0.00000131],
                             [ 0.00003117, 0.00000131, 0.00210299]]
    }
}


def build_frames(barrett_doc, frame_names):
    return [
        {
            'name': frame_name,
            'mass': barrett_doc[frame_name]['mass'],
            'center_of_mass': np.array([barrett_doc[frame_name]['center_of_mass']['X'],
                                        barrett_doc[frame_name]['center_of_mass']['Y'],
                                        barrett_doc[frame_name]['center_of_mass']['Z']]),
            'principal_moments': np.array([barrett_doc[frame_name]['principal_moments']['Px'],
                                           barrett_doc[frame_name]['principal_moments']['Py'],
                                           barrett_doc[frame_name]['principal_moments']['Pz']]),
            'principal_axis': np.array([barrett_doc[frame_name]['principal_axis']['Ix'],
                                        barrett_doc[frame_name]['principal_axis']['Iy'],
                                        barrett_doc[frame_name]['principal_axis']['Iz']]).T,  # [Ix, Iy, Iz] column-wise
            'tensor_at_mass': np.array(barrett_doc[frame_name]['tensor_at_mass']),
            'tensor_at_origin': np.array(barrett_doc[frame_name]['tensor_at_origin'])
        } for frame_name in frame_names]

def principal_moments_from_tensor(inertia):
        moments, _ = np.linalg.eig(inertia)
        idx = moments.argsort()
        return moments[idx]
        # return moments

def principal_axis_from_tensor(inertia):
        moments, axes = np.linalg.eig(inertia)
        idx = moments.argsort()
        axes = axes[:, idx]
        return axes

def principal_decomposition_from_tensor(inertia):
    moments, axes = np.linalg.eig(inertia)
    idx = moments.argsort()
    moments = moments[idx]
    axes = axes[:, idx]
    return moments, axes

def tensor_from_principal_moments(moments, axes):
    return axes @ np.diag(moments) @ axes.T

def quaternion_from_matrix(matrix):
     if matrix.shape == (3, 3):
         matrix = np.vstack([np.hstack([matrix, np.zeros((3, 1))]),
                             np.array([0, 0, 0, 1])])
     return trafos.quaternion_from_matrix(matrix)

def euler_from_matrix(matrix, order='sxyz'):  # 's...' -> static frames, 'r...' -> rotating frames
    if matrix.shape == (3, 3):
        matrix = np.vstack([np.hstack([matrix, np.zeros((3, 1))]),
                            np.array([0, 0, 0, 1])])
    return trafos.euler_from_matrix(matrix, order)

def frame_to_mujoco(frame):
    quat = quaternion_from_matrix(frame['principal_axis'])  # TODO: check if the quaternion notation is correct: wxyz vs xyzw
    return f"""<inertial pos="{frame['center_of_mass'][0]:.8f} {frame['center_of_mass'][1]:.8f} {frame['center_of_mass'][2]:.8f}"
          mass="{frame['mass']}"
          quat="{quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f}"
          diaginertia="{frame['principal_moments'][0]:.8f} {frame['principal_moments'][1]:.8f} {frame['principal_moments'][2]:.8f}"/>"""
    # return f"""<inertial pos="{frame['center_of_mass'][0]} {frame['center_of_mass'][1]} {frame['center_of_mass'][2]}"
        #   mass="{frame['mass']}"
        #   fullinertia="{frame['tensor_at_origin'][0, 0]:.8f} {frame['tensor_at_origin'][1, 1]:.8f} {frame['tensor_at_origin'][2, 2]:.8f} {frame['tensor_at_origin'][0, 1]:.8f} {frame['tensor_at_origin'][0, 2]:.8f} {frame['tensor_at_origin'][1, 2]:.8f}"/>"""

def frame_to_urdf(frame):
    # quat = quaternion_from_matrix(frame['principal_axis'])
    tensor = frame['tensor_at_origin']
    euler = euler_from_matrix(frame['principal_axis'], order='sxyz')
#     return f"""<inertial>
#     <mass value="{frame['mass']:.8f}"/>
#     <origin xyz="{frame['center_of_mass'][0]:.8f} {frame['center_of_mass'][1]:.8f} {frame['center_of_mass'][2]:.8f}"/>
#     <inertia ixx="{tensor[0, 0]:.8f}" ixy="{tensor[0, 1]:.8f}" ixz="{tensor[0, 2]:.8f}"
#                               iyy="{tensor[1, 1]:.8f}" iyz="{tensor[1, 2]:.8f}"
#                                                izz="{tensor[2, 2]:.8f}"/>
# </inertial>"""
    return f"""<inertial>
    <mass value="{frame['mass']:.8f}"/>
    <origin xyz="{frame['center_of_mass'][0]:.8f} {frame['center_of_mass'][1]:.8f} {frame['center_of_mass'][2]:.8f}"
            rpy="{euler[0]:.8f} {euler[1]:.8f} {euler[2]:.8f}"/>
    <inertia ixx="{frame['principal_moments'][0]:.8f}" ixy="0"          ixz="0"
                              iyy="{frame['principal_moments'][1]:.8f}" iyz="0"
                                               izz="{frame['principal_moments'][2]:.8f}"/>
</inertial>"""

def adjust_sign(eigenvectors, reference_vectors):
    for i in range(eigenvectors.shape[1]):
        ref_vec = reference_vectors[:, i] / np.linalg.norm(reference_vectors[:, i])
        eig_vec = eigenvectors[:, i] / np.linalg.norm(eigenvectors[:, i])
        if np.dot(ref_vec, eig_vec) < 0:
            eigenvectors[:, i] *= -1
    return eigenvectors


if __name__ == '__main__':

    frames = build_frames(barrett_doc, frame_names)

    for frame in frames:
        p_moments, p_axes = principal_decomposition_from_tensor(frame['tensor_at_mass'])

        tensor_at_mass = tensor_from_principal_moments(p_moments, p_axes)


        print(f"\n{frame['name']}")
        # print(f'principal moments from doc:    {frame["principal_moments"]}')
        # print(f'principal moments from tensor: {p_moments}')
        print(f'principal moments form doc: \n{frame["principal_moments"]}')
        print(f'principal moments from tensor: \n{p_moments}')
        print(f'principal axis from doc: \n{frame["principal_axis"]}')
        print(f'principal quaternion from doc: \n{quaternion_from_matrix(frame["principal_axis"])}')
        print(f'principal axis from tensor: \n{p_axes}')
        print(f'axis sign matching: \n{np.sign(p_axes * frame["principal_axis"])}')
        print(f'tensor at mass from doc:       \n{frame["tensor_at_mass"]}')
        print(f'tensor at mass from principal: \n{tensor_at_mass}')
        

        # moment_diff = np.linalg.norm(frame['principal_moments'] - p_moments)
        # axis_diff = np.linalg.norm(frame['principal_axis'] - p_axes)
        # print(f'moment diff: {moment_diff}, axis diff: {axis_diff}')

    print('\nMujoco:')
    for frame in frames:
        print(f"\n{frame['name']}")
        print(frame_to_mujoco(frame))

    print('\nURDF:')
    for frame in frames:
        print(f"\n{frame['name']}")
        print(frame_to_urdf(frame))