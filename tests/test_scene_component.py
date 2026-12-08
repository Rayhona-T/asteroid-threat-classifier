import unittest
from unittest.mock import Mock, patch

from streamlit_asteroid_scene import streamlit_asteroid_scene


class SceneComponentTests(unittest.TestCase):
    def test_visualization_parameters_are_forwarded_as_component_data(self) -> None:
        parameters = {
            "brightness": 0.8,
            "diameter": 0.6,
            "distance": 0.4,
            "velocity": 0.7,
        }
        readout = {
            "diameter": "1.25 km",
            "velocity": "15.00 km/s",
            "magnitude": "18.20 mag",
            "distance": "500000.00 km",
        }
        mount = Mock()

        with patch(
            "streamlit_asteroid_scene._asteroid_scene_component",
            return_value=mount,
        ) as component_factory:
            streamlit_asteroid_scene(
                key="scene-test",
                height=560,
                visualization_parameters=parameters,
                readout_values=readout,
            )

        component_factory.assert_called_once_with()
        mount.assert_called_once_with(
            key="scene-test",
            data={
                "component_height": 560,
                "visualization_parameters": parameters,
                "readout_values": readout,
            },
            width="stretch",
            height=560,
        )


if __name__ == "__main__":
    unittest.main()
