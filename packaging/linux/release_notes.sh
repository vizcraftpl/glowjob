#!/usr/bin/env bash
# Prints the "## Linux" section of the release notes for version $1: copy-paste download + install commands
# for every Linux package that linux.yml attaches. Used by linux.yml to fill in every release's notes.
#   bash packaging/linux/release_notes.sh 1.3.13
set -euo pipefail
V="$1"
U="https://github.com/vizcraftpl/glowjob/releases/download/v$V"

block() {  # title, then the commands for x86_64, then for ARM64
  local title="$1" x="$2" a="$3"
  printf '### %s\n\nIntel/AMD (x86_64):\n```bash\n%s\n```\nARM64 (aarch64):\n```bash\n%s\n```\n\n' "$title" "$x" "$a"
}

cat <<HDR
## Linux (x86_64 and ARM64)

Pick your distribution and paste the commands into a terminal. Not sure which PC you have? \`uname -m\` prints \`x86_64\` (Intel/AMD) or \`aarch64\` (ARM64).

HDR

block "Debian, Ubuntu, Mint, Pop!_OS" \
"wget $U/glowjob_${V}-1_amd64.deb
sudo apt install ./glowjob_${V}-1_amd64.deb" \
"wget $U/glowjob_${V}-1_arm64.deb
sudo apt install ./glowjob_${V}-1_arm64.deb"

block "Fedora, RHEL, Rocky, Alma" \
"wget $U/glowjob-${V}-1.x86_64.rpm
sudo dnf install ./glowjob-${V}-1.x86_64.rpm" \
"wget $U/glowjob-${V}-1.aarch64.rpm
sudo dnf install ./glowjob-${V}-1.aarch64.rpm"

block "openSUSE" \
"wget $U/glowjob-${V}-1.x86_64.rpm
sudo zypper install --allow-unsigned-rpm ./glowjob-${V}-1.x86_64.rpm" \
"wget $U/glowjob-${V}-1.aarch64.rpm
sudo zypper install --allow-unsigned-rpm ./glowjob-${V}-1.aarch64.rpm"

block "Arch, Manjaro, EndeavourOS" \
"wget $U/glowjob-${V}-1-x86_64.pkg.tar.zst
sudo pacman -U ./glowjob-${V}-1-x86_64.pkg.tar.zst" \
"wget $U/glowjob-${V}-1-aarch64.pkg.tar.zst
sudo pacman -U ./glowjob-${V}-1-aarch64.pkg.tar.zst"

block "Any distribution: AppImage (no install)" \
"wget $U/GlowJob-${V}-x86_64.AppImage
chmod +x GlowJob-${V}-x86_64.AppImage
./GlowJob-${V}-x86_64.AppImage" \
"wget $U/GlowJob-${V}-aarch64.AppImage
chmod +x GlowJob-${V}-aarch64.AppImage
./GlowJob-${V}-aarch64.AppImage"

printf '%s\n\n' "If the AppImage doesn't start, install FUSE 2 (Ubuntu/Debian: \`sudo apt install libfuse2\`; Fedora: \`sudo dnf install fuse-libs\`)."

block "Any distribution: plain archive (no install)" \
"wget $U/glowjob-${V}-linux-x86_64.tar.gz
tar -xzf glowjob-${V}-linux-x86_64.tar.gz
./glowjob/glowjob" \
"wget $U/glowjob-${V}-linux-aarch64.tar.gz
tar -xzf glowjob-${V}-linux-aarch64.tar.gz
./glowjob/glowjob"

cat <<'FTR'
**Uninstall:** `sudo apt remove glowjob` · `sudo dnf remove glowjob` · `sudo zypper remove glowjob` · `sudo pacman -R glowjob` (AppImage / archive: just delete the file or folder).

On Linux GlowJob runs its AI on the CPU (no NPU support there) and upscales through Vulkan.
FTR
