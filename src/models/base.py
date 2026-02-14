"""Base model definitions for Weave evaluations.

Provides a base pattern for creating Weave Model subclasses that can be
evaluated. Models must implement a predict method (or infer/forward/invoke)
decorated with @weave.op. Model parameters are tracked as part of the
evaluation record for reproducibility.

Reference: weave/flow/model.py (Model class)
"""

import logging
from typing import Any

import weave
from weave import Model

logger = logging.getLogger(__name__)


class ExampleModel(Model):
    """A simple example model that echoes input or calls an LLM.

    This serves as a template for creating your own evaluation models.
    Replace the predict method with your actual inference logic.

    Attributes:
        model_name: Identifier for the model being used.
        prompt_template: Template string with a {question} placeholder.
        temperature: Sampling temperature for generation.

    Examples:
        >>> model = ExampleModel(
        ...     model_name="echo",
        ...     prompt_template="Answer: {question}",
        ... )
    """

    model_name: str = "echo"
    prompt_template: str = "Answer the following question: {question}"
    temperature: float = 0.7

    @weave.op
    async def predict(self, question: str) -> dict[str, Any]:
        """Generate a prediction for the given question.

        This example implementation returns the formatted prompt as output.
        Replace this with your actual model inference logic (e.g., an
        OpenAI API call).

        Args:
            question: The input question to answer.

        Returns:
            A dict containing the generated text and model metadata.
        """
        formatted_prompt = self.prompt_template.format(question=question)

        # Replace this with your actual LLM call, e.g.:
        # response = openai.chat.completions.create(
        #     model=self.model_name,
        #     messages=[{"role": "user", "content": formatted_prompt}],
        #     temperature=self.temperature,
        # )
        # generated_text = response.choices[0].message.content

        generated_text = formatted_prompt  # Echo for demonstration

        logger.debug("Model '%s' generated output for: %s", self.model_name, question)
        return {
            "generated_text": generated_text,
            "model_name": self.model_name,
        }
