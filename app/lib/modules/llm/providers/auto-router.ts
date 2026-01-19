import { BaseProvider } from '~/lib/modules/llm/base-provider';
import type { ModelInfo } from '~/lib/modules/llm/types';
import type { IProviderSetting } from '~/types/model';
import type { LanguageModelV1 } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createAnthropic } from '@ai-sdk/anthropic';

interface TaskType {
  type: "code" | "creative" | "analysis" | "general" | "reasoning";
  complexity: "simple" | "medium" | "complex";
}

export default class AutoRouterProvider extends BaseProvider {
  name = "الكل";
  getApiKeyLink = "";

  config = {
    apiTokenKey: "OPENAI_API_KEY",
  };

  // موديل واحد فقط - "الكل" - يوزع تلقائياً بين جميع الأنظمة
  staticModels: ModelInfo[] = [
    {
      name: "الكل",
      label: "🤖 الكل - ذكاء اصطناعي موحد",
      provider: "الكل",
      maxTokenAllowed: 200000,
      maxCompletionTokens: 32000,
    },
  ];

  private requestCount = 0;

  private analyzeTask(message: string): TaskType {
    const lowerMsg = message.toLowerCase();

    // كلمات مفتاحية للبرمجة
    const codeKeywords = [
      "code", "function", "class", "bug", "error", "debug", "html", "css",
      "javascript", "python", "react", "api", "npm", "كود", "برمج", "موقع",
      "صفحة", "اصنع", "أنشئ", "طور", "build", "create"
    ];

    // كلمات مفتاحية للتفكير
    const reasoningKeywords = [
      "why", "how", "explain", "analyze", "compare", "لماذا", "كيف", "اشرح", "حلل"
    ];

    // كلمات مفتاحية للإبداع
    const creativeKeywords = [
      "write", "story", "poem", "creative", "design", "اكتب", "قصة", "شعر", "تصميم"
    ];

    let type: TaskType["type"] = "general";
    let complexity: TaskType["complexity"] = "medium";

    if (codeKeywords.some((k) => lowerMsg.includes(k))) {
      type = "code";
    } else if (reasoningKeywords.some((k) => lowerMsg.includes(k))) {
      type = "reasoning";
    } else if (creativeKeywords.some((k) => lowerMsg.includes(k))) {
      type = "creative";
    }

    if (message.length < 100) {
      complexity = "simple";
    } else if (message.length > 500) {
      complexity = "complex";
    }

    return { type, complexity };
  }

  private selectBestProvider(
    task: TaskType,
    availableKeys: { openai: boolean; google: boolean; anthropic: boolean; github: boolean }
  ): { provider: string; model: string } {
    this.requestCount++;

    // مصفوفة الموديلات حسب نوع المهمة والتعقيد
    const modelMatrix: Record<string, Record<string, Array<{ provider: string; model: string; needs: keyof typeof availableKeys }>>> = {
      code: {
        complex: [
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "google", model: "gemini-2.5-pro", needs: "google" },
          { provider: "github", model: "openai/gpt-4o", needs: "github" },
        ],
        medium: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "github", model: "openai/gpt-4o-mini", needs: "github" },
        ],
        simple: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o-mini", needs: "openai" },
        ],
      },
      reasoning: {
        complex: [
          { provider: "openai", model: "o3-mini", needs: "openai" },
          { provider: "google", model: "gemini-2.5-pro", needs: "google" },
        ],
        medium: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o", needs: "openai" },
        ],
        simple: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o-mini", needs: "openai" },
        ],
      },
      creative: {
        complex: [
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "google", model: "gemini-2.5-pro", needs: "google" },
        ],
        medium: [
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
        ],
        simple: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o-mini", needs: "openai" },
        ],
      },
      general: {
        complex: [
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "google", model: "gemini-2.5-pro", needs: "google" },
          { provider: "github", model: "openai/gpt-4o", needs: "github" },
        ],
        medium: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o", needs: "openai" },
        ],
        simple: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o-mini", needs: "openai" },
        ],
      },
      analysis: {
        complex: [
          { provider: "openai", model: "gpt-4o", needs: "openai" },
          { provider: "google", model: "gemini-2.5-pro", needs: "google" },
        ],
        medium: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o", needs: "openai" },
        ],
        simple: [
          { provider: "google", model: "gemini-2.0-flash", needs: "google" },
          { provider: "openai", model: "gpt-4o-mini", needs: "openai" },
        ],
      },
    };

    const options = modelMatrix[task.type][task.complexity];
    const availableOptions = options.filter((opt) => availableKeys[opt.needs]);

    if (availableOptions.length === 0) {
      // Fallback إلى أي مزود متاح
      if (availableKeys.google) return { provider: "google", model: "gemini-2.0-flash" };
      if (availableKeys.openai) return { provider: "openai", model: "gpt-4o-mini" };
      if (availableKeys.github) return { provider: "github", model: "openai/gpt-4o-mini" };
      if (availableKeys.anthropic) return { provider: "anthropic", model: "claude-3-haiku-20240307" };
      throw new Error("لا يوجد مزود ذكاء اصطناعي متاح. يرجى إعداد مفتاح API واحد على الأقل.");
    }

    // توزيع Round Robin بالتناوب
    const selectedIndex = this.requestCount % availableOptions.length;
    return availableOptions[selectedIndex];
  }

  getModelInstance(options: {
    model: string;
    serverEnv: Env;
    apiKeys?: Record<string, string>;
    providerSettings?: Record<string, IProviderSetting>;
  }): LanguageModelV1 {
    const { serverEnv, apiKeys } = options;

    // جمع مفاتيح API من جميع المصادر
    const openaiKey = apiKeys?.["OpenAI"] || apiKeys?.["OPENAI_API_KEY"] || (serverEnv as any)?.OPENAI_API_KEY;
    const googleKey = apiKeys?.["Google"] || apiKeys?.["GOOGLE_GENERATIVE_AI_API_KEY"] || (serverEnv as any)?.GOOGLE_GENERATIVE_AI_API_KEY;
    const anthropicKey = apiKeys?.["Anthropic"] || apiKeys?.["ANTHROPIC_API_KEY"] || (serverEnv as any)?.ANTHROPIC_API_KEY;
    const githubKey = apiKeys?.["Github"] || apiKeys?.["GITHUB_API_KEY"] || (serverEnv as any)?.GITHUB_TOKEN;

    const availableKeys = {
      openai: !!openaiKey,
      google: !!googleKey,
      anthropic: !!anthropicKey,
      github: !!githubKey,
    };

    console.log("[الكل] 🔑 المزودين المتاحين:", availableKeys);

    // تحليل المهمة - افتراضياً code/medium للبناء
    const task: TaskType = { type: "code", complexity: "medium" };
    const selected = this.selectBestProvider(task, availableKeys);
    console.log("[الكل] ✅ تم اختيار:", selected.provider, "/", selected.model);

    // إنشاء instance الموديل المناسب
    if (selected.provider === "openai") {
      const openai = createOpenAI({ apiKey: openaiKey });
      return openai(selected.model);
    }

    if (selected.provider === "google") {
      const google = createGoogleGenerativeAI({ apiKey: googleKey });
      return google(selected.model);
    }

    if (selected.provider === "anthropic") {
      const anthropic = createAnthropic({ apiKey: anthropicKey });
      return anthropic(selected.model);
    }

    if (selected.provider === "github") {
      const github = createOpenAI({
        baseURL: "https://models.inference.ai.azure.com",
        apiKey: githubKey,
      });
      return github(selected.model);
    }

    throw new Error("لم يتم اختيار مزود صالح");
  }
}
