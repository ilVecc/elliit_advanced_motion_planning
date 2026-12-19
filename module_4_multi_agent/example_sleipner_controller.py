import rospy
import numpy as np

from geometry_msgs.msg import Twist as TwistMsg
from sensor_msgs.msg import LaserScan as LaserScanMsg
from nav_msgs.msg import Odometry as OdometryMsg



class Controller():

    def __init__(self):
        self._pose : np.ndarray
        self._sub_odom = rospy.Subscriber("/base/odometry_controller/odometry", OdometryMsg, callback=self._cb_odom, queue_size=1)
        rospy.wait_for_message("/base/odometry_controller/odometry", OdometryMsg)
        self._scans : np.ndarray
        self._sub_laser = rospy.Subscriber("/scan_unified_filtered", LaserScanMsg, callback=self._cb_laser, queue_size=1)
        rospy.wait_for_message("/scan_unified_filtered", LaserScanMsg)

        self._pub_cmd = rospy.Publisher("/base/twist_mux/command_teleop_keyboard", TwistMsg, queue_size=1)
        self.controller()  # will lock


    def controller(self):
        while not rospy.is_shutdown():
            # YOUR CONTROL LAW
            
            print(self._pose)

            msg = TwistMsg()
            msg.linear.x = 0.0
            msg.linear.y = 0.0
            msg.angular.z = 0.0
            self._pub_cmd.publish(msg)


    def _cb_laser(self, msg: LaserScanMsg):
        self._scans = np.array(msg.ranges)

    def _cb_odom(self, msg : OdometryMsg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self._pose = np.array([pos.x, pos.y, 2*np.arctan2(ori.z, ori.w)])


if __name__ == "__main__":
    rospy.init_node("sleipner_controller", anonymous=False)
    
    Controller()  # will lock
    