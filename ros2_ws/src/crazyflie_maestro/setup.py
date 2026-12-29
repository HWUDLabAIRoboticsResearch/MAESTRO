from setuptools import find_packages, setup

package_name = 'crazyflie_maestro'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/maestro_fleet.yaml', 'config/crazyflies.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aimbeyond',
    maintainer_email='as2397@hw.ac.uk',
    description='Flies a trained MAESTRO swarm policy on the fleet from plain-language instructions.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'maestro_control = crazyflie_maestro.maestro_control:main',
            'sim_fleet = crazyflie_maestro.sim_fleet:main',
        ],
    },
)
