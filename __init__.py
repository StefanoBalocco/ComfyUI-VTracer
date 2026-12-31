from comfy_api.latest import ComfyExtension

from .nodes import VTracerImageToSVG

WEB_DIRECTORY = "./js"


class VTracerExtension(ComfyExtension):
    async def get_node_list(self):
        return [VTracerImageToSVG]


async def comfy_entrypoint() -> VTracerExtension:
    return VTracerExtension()
