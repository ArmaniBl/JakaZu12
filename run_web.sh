#!/usr/bin/env bash
set -eo pipefail
workspace_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$workspace_dir/setup_isaac.bash"
web_python="$workspace_dir/.venv-rangevision/bin/python"
if [[ -x "$web_python" ]]; then
    package_prefix=$(ros2 pkg prefix ur10_isaac_moveit_config)
    exec "$web_python" "$package_prefix/lib/ur10_isaac_moveit_config/welding_web.py" --workspace "$workspace_dir" "$@"
fi
exec ros2 run ur10_isaac_moveit_config welding_web.py --workspace "$workspace_dir" "$@"
