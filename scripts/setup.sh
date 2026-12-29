set -e
set -o xtrace

apt-get update && apt-get install -y curl openssh-server tmux
UV_INSTALL_DIR=/usr/local/bin curl -LsSf https://astral.sh/uv/install.sh | sh

mkdir -p /run/sshd
/usr/sbin/sshd
touch "$HOME/.no_auto_tmux"
