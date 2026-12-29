#!/bin/bash
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  echo "run with sudo: sudo bash $0"
  exit 1
fi
USER_NAME="${SUDO_USER:-$USER}"
CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")

apt-get update
apt-get install -y software-properties-common curl
add-apt-repository -y universe

if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  VER=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${VER}/ros2-apt-source_${VER}.${CODENAME}_all.deb"
  apt-get install -y /tmp/ros2-apt-source.deb
fi

apt-get update

CRAZYFLIE_PKGS=$(apt-cache pkgnames ros-jazzy-crazyflie | sort | tr '\n' ' ')
echo "Crazyflie packages: $CRAZYFLIE_PKGS"
apt-get install -y ros-jazzy-ros-base ros-dev-tools \
  libboost-program-options-dev libusb-1.0-0-dev \
  ros-jazzy-motion-capture-tracking ros-jazzy-tf-transformations $CRAZYFLIE_PKGS \
  python3-pyqt5 python3-numpy python3-scipy python3-yaml python3-pip

[ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || rosdep init

cat > /etc/udev/rules.d/99-bitcraze.rules <<'RULES'
SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="7777", MODE="0664", GROUP="plugdev"
SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="0101", MODE="0664", GROUP="plugdev"
SUBSYSTEM=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="5740", MODE="0664", GROUP="plugdev"
RULES
udevadm control --reload-rules
udevadm trigger
usermod -aG plugdev "$USER_NAME"

echo
echo "ROS 2 Jazzy and the Crazyflie dependencies are installed."
