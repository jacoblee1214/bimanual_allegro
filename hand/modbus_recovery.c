/*
 * hand/modbus_recovery.c — LD_PRELOAD helper enabling libmodbus error recovery for Allegro Hand V6.
 *
 * Why this exists:
 *   In show_follow_real_20261210_163632_302403/launch.log (t=23s, 1796888245.396), the left hand
 *   ros2_control_node hit a single 200.3 ms libmodbus timeout (the Wonik driver calls
 *   modbus_set_response_timeout(ctx, 0, 200000) without modbus_set_error_recovery). Once a
 *   Modbus TCP timeout occurs under MODBUS_ERROR_RECOVERY_NONE, libmodbus never flushes the stale
 *   reply or reconnects; left_hand_meas froze for 4493/5880 frames (76.4% of the run).
 *
 *   Intercepting modbus_set_response_timeout via LD_PRELOAD enables
 *   MODBUS_ERROR_RECOVERY_LINK | MODBUS_ERROR_RECOVERY_PROTOCOL and raises the timeout to 300 ms
 *   without modifying ~/v6f_manuse_teleoperation or ~/allegro_vision_teleop.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef struct _modbus modbus_t;
typedef enum {
    MODBUS_ERROR_RECOVERY_NONE     = 0,
    MODBUS_ERROR_RECOVERY_LINK     = (1 << 1),
    MODBUS_ERROR_RECOVERY_PROTOCOL = (1 << 2)
} modbus_error_recovery_mode;

int modbus_set_response_timeout(modbus_t *ctx, uint32_t to_sec, uint32_t to_usec) {
    static int (*real_set_timeout)(modbus_t *, uint32_t, uint32_t) = NULL;
    static int (*real_set_recovery)(modbus_t *, modbus_error_recovery_mode) = NULL;

    if (!real_set_timeout) {
        real_set_timeout = dlsym(RTLD_NEXT, "modbus_set_response_timeout");
    }
    if (!real_set_recovery) {
        real_set_recovery = dlsym(RTLD_NEXT, "modbus_set_error_recovery");
    }

    int rc = 0;
    if (real_set_timeout) {
        uint32_t usec = (to_sec == 0 && to_usec < 300000) ? 300000 : to_usec;
        rc = real_set_timeout(ctx, to_sec, usec);
    }
    if (real_set_recovery && ctx) {
        real_set_recovery(
            ctx,
            (modbus_error_recovery_mode)(MODBUS_ERROR_RECOVERY_LINK | MODBUS_ERROR_RECOVERY_PROTOCOL)
        );
        fprintf(stderr, "[libmodbus_recovery] Enabled MODBUS_ERROR_RECOVERY_LINK|PROTOCOL (timeout=300ms)\n");
    }
    return rc;
}
