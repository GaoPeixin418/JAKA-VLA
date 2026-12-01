"""Offline contact acceptance for the archive-rig grasp dataset."""

def lab_forbidden_contact(pair):
    """Allow intended finger contact and the fixed base resting on the table."""
    arm = [name for name in pair if name.startswith(('left:', 'right:'))]
    if not arm:
        return False
    if len(arm) == 2:
        return True
    other = next(name for name in pair if name not in arm)
    if arm[0].endswith(':Link_0') and other == 'scene:table':
        return False
    return not (other == 'scene:box' and arm[0] in (
        'left:finger_left', 'left:finger_right', 'left:finger_third'))


def lab_bimanual_forbidden_contact(pair):
    """For bimanual relay handover, left and right fingers may touch scene:box; all other robot contacts are forbidden."""
    allowed = {
        'left:finger_left', 'left:finger_right', 'left:finger_third',
        'right:finger_left', 'right:finger_right', 'right:finger_third',
    }
    a, b = pair
    if 'scene:box' in (a, b):
        other = b if a == 'scene:box' else a
        if other in allowed:
            return False
    return any(s.startswith(('left:', 'right:')) for s in (a, b))
