"""Task prompts: the X1W sim training texts (arm-only variants), reused so the sim pretraining transfers.

forward = nonav forward prompt (bag already within reach in front), reverse = two-task reverse prompt.
"""
PROMPTS = {
    'forward': (
        'Pick up the takeaway bag from the ground and put it into the rear basket. '
        'Keep the mobile base still, the bag already lies within reach in front of the robot. '
        'Move the arm above the bag, open the gripper, lower it onto the folded top of the bag and close the gripper to grasp it. '
        'Lift the bag, swing the arm back over the robot, lower the bag into the rear basket and open the gripper to release it. '
        'Finally move the arm up out of the basket, close the gripper and return the arm to its home pose.'
    ),
    'reverse': (
        'Take the takeaway bag out of the rear basket and place it on the ground in front of the robot. '
        'Keep the mobile base still. '
        'Reach back into the rear basket with the arm, open the gripper, lower it onto the folded top of the bag and close the gripper to grasp it. '
        'Lift the bag out of the basket, swing the arm forward, lower the bag onto the ground in front of the robot and open the gripper to release it. '
        'Finally move the arm up away from the bag, close the gripper and return the arm to its home pose.'
    ),
}
