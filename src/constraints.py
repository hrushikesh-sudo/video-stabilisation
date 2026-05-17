for n in range(N):
        for ax, ay in corners:
            sx, sy = ax - ox, ay - oy
            # Linearized small-angle warp deltas in image coords.
            dx_expr = (delta[n][0] * (2*ax * sy / f + W*sx/2/f)
                       + delta[n][1] * (f - 2*ax * sx / f - W*sx/2/f)
                       + delta[n][2] * (-sy))
            prob += dx_expr >= 0

            dx_expr = (delta[n][0] * (2*ax * sy / f - W*sx/2/f)
                       + delta[n][1] * (f - 2*ax * sx / f + W*sx/2/f)
                       + delta[n][2] * (-sy))
            prob += dx_expr <= 0

            dy_expr = (delta[n][0] * (-f + 2*ay * sy / f - H*sy/2/f)
                       + delta[n][1] * (- 2*ay * sy / f+ H*sx/2/f)
                       + delta[n][2] * (sx))
            prob += dy_expr >= 0

            dy_expr = (delta[n][0] * (-f + 2*ay * sy / f + H*sy/2/f)
                       + delta[n][1] * (- 2*ay * sy / f- H*sx/2/f)
                       + delta[n][2] * (sx))
            prob += dy_expr <= 0