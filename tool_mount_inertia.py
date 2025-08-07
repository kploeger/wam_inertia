import numpy as np

density = 1450
outer_diameter = 0.085
approx_inner_diameter = 0.055
height = 0.008

def cylinder_mass(density, radius, height):
    V = np.pi * radius**2 * height
    m = density * V
    return m

def cylinder_inertia_at_mass(density, radius, height):
    m = cylinder_mass(density, radius, height)
    Ixy = 1/12 * m * (3*radius**2 + height**2)
    Iz = 1/2 * m * radius**2
    return np.diag([Ixy, Ixy, Iz])

def translate_inertia_tensor(inertia_tensor, mass, translation):
    dx, dy, dz = translation
    dx2, dy2, dz2 = dx**2, dy**2, dz**2
    m_dx2 = mass * dx2
    m_dy2 = mass * dy2
    m_dz2 = mass * dz2

    # Parallel axis theorem application for new inertia tensor components
    new_inertia_tensor = np.array([
        [inertia_tensor[0,0] + m_dy2 + m_dz2, inertia_tensor[0,1] - mass*dx*dy,    inertia_tensor[0,2] - mass*dx*dz],
        [inertia_tensor[1,0] - mass*dy*dx,    inertia_tensor[1,1] + m_dx2 + m_dz2, inertia_tensor[1,2] - mass*dy*dz],
        [inertia_tensor[2,0] - mass*dz*dx,    inertia_tensor[2,1] - mass*dz*dy,    inertia_tensor[2,2] + m_dx2 + m_dy2]
    ])
    return new_inertia_tensor


def main():
    total_mass = cylinder_mass(density, outer_diameter/2, height) - cylinder_mass(density, approx_inner_diameter/2, height)
    total_inertia = cylinder_inertia_at_mass(density, outer_diameter/2, height) - cylinder_inertia_at_mass(density, approx_inner_diameter/2, height)
    inertia_at_mounting_point = translate_inertia_tensor(total_inertia, total_mass, np.array([0, 0, height/2]))

    print(f"total mass: {total_mass}kg")
    print("total inertia at mass: [[", end="")
    print("],\n                        [".join([", ".join(f"{item: .8f}" for item in row) for row in total_inertia]), "]]")
    print("total inertia at origin: [[", end="")
    print("],\n                          [".join([", ".join(f"{item: .8f}" for item in row) for row in inertia_at_mounting_point]), "]]")

if __name__ == '__main__':
    main()




