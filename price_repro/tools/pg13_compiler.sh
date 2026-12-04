# Compiler settings used for the PG13.1 PilotScope fork on modern GNU/Linux.
# Preserve an explicitly chosen CFLAGS value. Probe individual warning names
# because return-mismatch was introduced after older supported GCC versions.
if [[ -z ${CFLAGS+x} ]]; then
    CFLAGS='-O1 -g0 -std=gnu17 -fcommon'
    for warning in implicit-function-declaration incompatible-pointer-types return-mismatch int-conversion; do
        if printf 'int main(void){return 0;}\n' | "${CC:-cc}" -std=gnu17 -Werror \
                "-Wno-error=$warning" -x c -fsyntax-only - 2>/dev/null; then
            CFLAGS+=" -Wno-error=$warning"
        fi
    done
    export CFLAGS
fi
