#!/bin/bash
# Enable /dev/ttyTHS1 (Orin UARTB, serial@3110000) = the UART wired to Pixhawk TELEM2
# on the Holybro baseboard.  NVIDIA's stock Orin NX devkit device tree ships it
# "disabled", so ttyTHS1 does not exist and the Pixhawk can't be reached.
#
#   sudo ./scripts/enable_ttyTHS1.sh      then reboot
#   sudo ./scripts/enable_ttyTHS1.sh --undo   (restore the original boot config)
#
# What it does (nothing else is touched):
#   1. builds a 1-line overlay  serial@3110000 { status = "okay"; }
#   2. merges it into a COPY of the current kernel DTB -> /boot/dtb/kernel-nidar-uart2.dtb
#   3. adds a boot entry "nidar" (copy of "primary" with that DTB) and makes it DEFAULT.
#      The original "primary" entry stays; it can be picked in the boot menu
#      (HDMI/serial console) if anything goes wrong.  Backup: extlinux.conf.nidar-backup
set -e
[ "$EUID" -eq 0 ] || { echo "run with sudo"; exit 1; }
C=/boot/extlinux/extlinux.conf
NEW=/boot/dtb/kernel-nidar-uart2.dtb

if [ "$1" = "--undo" ]; then
  [ -f $C.nidar-backup ] || { echo "no backup $C.nidar-backup - nothing to undo"; exit 1; }
  cp $C.nidar-backup $C && rm -f $NEW && sync
  echo "restored original $C - reboot to apply"; exit 0
fi

SRC=$(awk '/^LABEL primary/{p=1} p && $1=="FDT"{print $2; exit}' $C)
[ -f "$SRC" ] || { echo "could not find the primary FDT in $C"; exit 1; }
for t in dtc fdtoverlay fdtget; do command -v $t >/dev/null || { echo "missing $t (apt install device-tree-compiler)"; exit 1; }; done

TMP=$(mktemp -d)
cat > $TMP/uart2.dts <<'DTS'
/dts-v1/;
/plugin/;
/ {
	overlay-name = "NIDAR: enable UARTB (/dev/ttyTHS1) for Pixhawk TELEM2";
	fragment@0 {
		target-path = "/serial@3110000";
		__overlay__ { status = "okay"; };
	};
};
DTS
dtc -q -@ -I dts -O dtb -o $TMP/uart2.dtbo $TMP/uart2.dts
fdtoverlay -i "$SRC" -o $TMP/new.dtb $TMP/uart2.dtbo
[ "$(fdtget -t s $TMP/new.dtb /serial@3110000 status)" = "okay" ] || { echo "overlay failed"; exit 1; }
# safety: the new tree must differ from the original in exactly that one line
dtc -q -I dtb -O dts "$SRC" > $TMP/a.dts; dtc -q -I dtb -O dts $TMP/new.dtb > $TMP/b.dts
N=$(diff $TMP/a.dts $TMP/b.dts | grep -c '^[<>]' || true)
[ "$N" = "2" ] || { echo "unexpected DTB diff ($N lines) - aborting"; diff $TMP/a.dts $TMP/b.dts | head; exit 1; }
cp $TMP/new.dtb $NEW

[ -f $C.nidar-backup ] || cp $C $C.nidar-backup
if ! grep -q "^LABEL nidar" $C; then
  python3 - "$C" "$NEW" <<'PY'
import sys
path, dtb = sys.argv[1], sys.argv[2]
lines = open(path).read().splitlines()
start = next(i for i, l in enumerate(lines) if l.strip() == "LABEL primary")
end = next((i for i in range(start + 1, len(lines))
            if not lines[i].strip() or lines[i].lstrip().startswith(("#", "LABEL "))), len(lines))
new = []
for l in lines[start:end]:
    s = l.strip()
    if s == "LABEL primary": new.append("LABEL nidar")
    elif s.startswith("MENU LABEL"): new.append(l.replace(s, "MENU LABEL primary kernel + ttyTHS1 for Pixhawk (NIDAR)"))
    elif s.startswith("FDT "): new.append(l.replace(s, "FDT " + dtb))
    else: new.append(l)
while new and not new[-1].strip(): new.pop()
head = ["DEFAULT nidar" if l.strip() == "DEFAULT primary" else l for l in lines[:start]]
open(path, "w").write("\n".join(head + new + [""] + lines[start:]) + "\n")
PY
fi
sync
rm -rf $TMP
echo "== $C now:"; grep -vE '^\s*#|^\s*$' $C
echo
echo "Done. Reboot the Orin; then  ls -l /dev/ttyTHS1  should exist."
