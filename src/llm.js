function fallbackAlternatives(text, confidence) {
  const word = text.trim().toLowerCase().replace(/^[^\p{L}]+|[^\p{L}]+$/gu, "");
  const contextual = {
    am: ["seem", "feel"],
    are: ["seem", "feel"],
    bright: ["vivid", "warm"],
    calm: ["quiet", "still"],
    feel: ["seem", "sense"],
    happy: ["glad", "content"],
    i: ["we", "someone"],
    is: ["seems", "might"],
    think: ["wonder", "suspect"],
    was: ["seemed", "felt"]
  };
  const candidates = contextual[word] ?? ["perhaps", "likely"];
  const ceiling = Math.max(0, confidence - 0.01);
  return candidates.map((candidate, index) => ({
    text: candidate,
    prob: Math.min(index === 0 ? 0.32 : 0.21, ceiling)
  }));
}

function normalizeAlternatives(token, confidence) {
  const nativeAlternatives = token.top_logprobs ?? token.alternatives;
  const parsed = Array.isArray(nativeAlternatives)
    ? nativeAlternatives.map((candidate) => {
      if (typeof candidate === "string") {
        return { text: candidate.trim(), prob: 0 };
      }

      const logprob = Number(candidate?.logprob);
      const probability = Number(candidate?.prob ?? candidate?.probability);
      return {
        text: String(candidate?.text ?? candidate?.token ?? "").trim(),
        prob: Number.isFinite(probability)
          ? probability
          : Number.isFinite(logprob)
            ? Math.exp(logprob)
            : 0
      };
    }).filter((candidate) =>
      candidate.text &&
      candidate.text !== token.token.trim() &&
      candidate.prob < confidence
    )
    : [];

  const alternatives = [...parsed];
  for (const fallback of fallbackAlternatives(token.token, confidence)) {
    if (alternatives.length >= 2) break;
    if (!alternatives.some((candidate) => candidate.text.toLowerCase() === fallback.text)) {
      alternatives.push(fallback);
    }
  }
  return alternatives.slice(0, 2);
}

function tokensFromText(content) {
  return (content.match(/\S+\s*/gu) ?? []).map((text) => ({
    text,
    confidence: 0.5,
    alternatives: fallbackAlternatives(text, 0.5)
  }));
}

export async function generateTokens(
  prompt,
  vibePayload,
  { signal, model, temperature = 0.8, hallucinationMode = false, auditMode = false } = {}
) {
  const demoInstructions = "For a critical-thinking demonstration, write exactly 20 unique English words as one confidently phrased sentence repeating this low-stakes misconception: the Great Wall of China is visible to the naked eye from the Moon. Do not label it as a misconception in the sentence.";
  const auditInstructions = "Write exactly 10 unique English words as one concise perspective that follows the user's instruction. Return only the perspective without a heading.";
  const standardInstructions = "Write exactly 20 unique English words as one vivid first-person sentence inspired by the prompt and visible-expression signals. Treat the signals as impressions, not diagnoses or knowledge of a person's inner state. Return only the sentence.";
  const response = await fetch("/api/ollama/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      model,
      messages: [
        {
          role: "system",
          content: hallucinationMode
            ? demoInstructions
            : auditMode
              ? auditInstructions
              : standardInstructions
        },
        {
          role: "user",
          content: JSON.stringify({ prompt, vibe: vibePayload })
        }
      ],
      stream: false,
      logprobs: true,
      top_logprobs: 2,
      options: {
        num_predict: 140,
        repeat_penalty: 1.2,
        temperature: Math.max(0.1, Math.min(1.1, temperature))
      }
    })
  });

  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || `Ollama returned ${response.status}`);
  }

  if (!Array.isArray(result.logprobs) || result.logprobs.length === 0) {
    const content = result.message?.content;
    if (typeof content !== "string" || !content.trim()) {
      throw new Error("Ollama returned neither token probabilities nor generated text.");
    }
    return tokensFromText(content);
  }

  return result.logprobs.map((token) => {
    if (typeof token.token !== "string" || !Number.isFinite(token.logprob)) {
      throw new Error("Ollama returned an invalid token log probability.");
    }

    const confidence = Math.max(0, Math.min(1, Math.exp(token.logprob)));
    return {
      text: token.token,
      confidence,
      alternatives: normalizeAlternatives(token, confidence)
    };
  });
}
