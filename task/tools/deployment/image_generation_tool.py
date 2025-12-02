from typing import Any

from aidial_sdk.chat_completion import Message
from pydantic import StrictStr

from task.tools.deployment.base import DeploymentTool
from task.tools.models import ToolCallParams


class ImageGenerationTool(DeploymentTool):

    async def _execute(self, tool_call_params: ToolCallParams) -> str | Message:
        #TODO:
        # In this override impl we just need to add extra actions, we need to propagate attachment to the Choice since
        # in DeploymentTool they were propagated to the stage only as files. The main goal here is show pictures in chat
        # (DIAL Chat support special markdown to load pictures from DIAL bucket directly to the chat)
        # ---
        # 1. Call parent function `_execute` and get result
        # 2. If attachments are present then filter only "image/png" and "image/jpeg"
        # 3. Append then as content to choice in such format `f"\n\r![image]({attachment.url})\n\r")`
        # 4. After iteration through attachment if message content is absent add such instruction:
        #    'The image has been successfully generated according to request and shown to user!'
        #    Sometimes models are trying to add generated pictures as well to content (choice), with this instruction
        #    we are notifing LLLM that it was done (but anyway sometimes it will try to add file 😅)
        result = await super()._execute(tool_call_params)
        if isinstance(result, Message) and result.custom_content and result.custom_content.attachments:
            image_attachments = [
                attachment for attachment in result.custom_content.attachments
                if attachment.type in ("image/png", "image/jpeg")
            ]
            for attachment in image_attachments:
                tool_call_params.choice.append_content(f"\n\r![image]({attachment.url})\n\r")
            if not result.content or result.content.strip() == "":
                tool_call_params.choice.append_content(
                    'The image has been successfully generated according to request and shown to user!'
                )
        return result

    @property
    def deployment_name(self) -> str:
        # TODO: provide deployment name for model that you have added to DIAL Core config (dall-e-3)
        return "dall-e-3"

    @property
    def name(self) -> str:
        # TODO: provide self-descriptive name
        return "image_generation_tool"

    @property
    def description(self) -> str:
        # TODO: provide tool description that will help LLM to understand when to use this tools and cover 'tricky'
        #  moments (not more 1024 chars)
        return (
            "Tool for generating images based on extensive textual descriptions. "
            "Useful for creating visual content, illustrations, and designs from detailed prompts. "
            "The tool accepts a prompt describing the desired image and can customize output "
            "based on parameters like image size, number of images, and style. "
            "Ideal for users needing high-quality images generated from text."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        # TODO: provide tool parameters JSON Schema:
        #  - prompt is string, description: "Extensive description of the image that should be generated.", required
        #  - there are 3 optional parameters: https://platform.openai.com/docs/guides/image-generation?image-generation-model=dall-e-3#customize-image-output
        #  - Sample: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/dall-e?tabs=dalle-3#call-the-image-generation-api
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Extensive description of the image that should be generated.",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of images to generate.",
                    "default": 1,
                },
                "size": {
                    "type": "string",
                    "description": "Size of the generated images. Options: '256x256', '512x512', '1024x1024'.",
                    "default": "1024x1024",
                },
                "response_format": {
                    "type": "string",
                    "description": "Format of the generated images. Options: 'url', 'b64_json'.",
                    "default": "url",
                },
            },
            "required": ["prompt"],
        }

