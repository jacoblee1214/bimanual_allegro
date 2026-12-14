from tools.home_graph import HAND_BRINGUP, conflicts


def test_hand_only_bringup_with_duplicate_names_can_stay():
    nodes = [(n, "/" + s) for n in HAND_BRINGUP for s in ("left", "right")]
    assert not conflicts(nodes + nodes, {"/right/joint_states", "/left/allegro/joint_states_urdf"})


def test_arm_bridge_and_unknown_namespaced_nodes_block():
    assert conflicts([("bridge", "/left/arm"), ("unknown", "/right")], set()) == [
        "/left/arm/bridge", "/right/unknown"]


def test_command_publisher_blocks_even_if_its_node_is_at_root():
    for topic in ("/right/allegro_hand_position_controller/commands", "/left/arm/joint_states"):
        assert conflicts([("other_run", "/")], {topic}) == [topic]
