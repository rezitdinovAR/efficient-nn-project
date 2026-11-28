# Материалы по квантизации и Triton

## С чего начать

1. Разобрать симметричную квантизацию по строкам, масштаб и упаковку двух 4-битных значений в байт. [Лекция курса о квантизации](https://youtube.com/watch?v=TyJkig2uR3c) · [Эталон проекта](../int4_inference/quant.py)
2. Проследить, как GEMM делится на блоки и где ядро распаковывает веса. [Туториал Triton](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) · [Ядра проекта](../int4_inference/kernels.py)
3. Сопоставить выигрыш по памяти с замерами скорости и перплексии. [Отчёт проекта](REPORT.md)

## Похожие проекты и дальнейшее чтение

- ШАД 2026, команда 2. Сравнивают слитое ядро с отдельной деквантизацией и BF16-умножением. [Отчёт](https://github.com/Alex-Andrv/project/blob/main/REPORT.md)
- ИТМО 2025, команда 8. Показывают расчёт сжатия с групповыми масштабами и отдельный замер полной модели. [Репозиторий](https://github.com/sashaboriskin/int4x4-to-fp16-linear)
- ИТМО 2025, команда 7. При сравнении результатов сверяйте формы матриц, режим инференса и бейзлайн. [Репозиторий](https://github.com/Mihail-Olegovich/Efficient-DL-Llama-3-Quant) · [Презентация](https://docs.google.com/presentation/d/1q5U9GySLYhBtQ6d-rHM0eitG6wglxUJGLER8AKyG--c/edit)
- GPTQ, групповая квантизация и калибровка. Дополнительные темы для изучения: асимметричная квантизация, SpinQuant, SmoothQuant и обучение в FP8/FP4. [Статья GPTQ](https://arxiv.org/abs/2210.17323)

## Аппаратное обеспечение и низкоуровневая оптимизация

- **Глоссарий по GPU от Modal**
  Подробное объяснение ключевых компонентов GPU, включая Streaming Multiprocessor и другие элементы архитектуры NVIDIA.
  [Читать далее](https://modal.com/gpu-glossary/device-hardware/streaming-multiprocessor)

- **Погружение в архитектуру TPU**
  Исчерпывающий обзор внутреннего устройства Tensor Processing Units от Google: от систолических массивов до многоуровневой топологии масштабируемых кластеров.
  [Читать далее](https://henryhmko.github.io/posts/tpu/tpu.html)

- **Как работают умножения матриц: техника тайлинга**
  Наглядное и интуитивное объяснение, почему тайлинг (tiling) ускоряет матричное умножение, как он связан с иерархией памяти GPU и почему это критически важно для трансформеров.
  [Читать далее](https://alvinwan.com/how-to-tile-matrix-multiplication/)

- **Арифметика вывода трансформеров: подсчёт памяти и задержек**
  Аналитический разбор потребления памяти, использования KV-кэша, пропускной способности и задержек при инференсе LLM.
  [Читать далее](https://kipp.ly/transformer-inference-arithmetic/)

## Масштабирование и распределённое обучение

- **UltraScale Playbook от Hugging Face**
  Практическое руководство по масштабированию обучения LLM на GPU, включая советы по оптимизации памяти, выбору стратегий параллелизма и эффективной утилизации оборудования.
  [Читать далее](https://huggingface.co/spaces/nanotron/ultrascale-playbook)

- **Scaling Book: подход DeepMind к масштабированию на TPU**
  Комплексный гайд по эффективному распределённому обучению масштабных моделей на TPU, с акцентом на со-дизайн программного и аппаратного стека (XLA, JAX, GSPMD).
  [Читать далее](https://jax-ml.github.io/scaling-book/)

## Архитектура и внутреннее устройство LLM

- **Сравнение современных архитектур LLM (2025)**
  Детальный обзор и сравнение ключевых архитектурных решений в актуальных моделях: DeepSeek-V3, Llama 4, Gemma 3, Qwen3, Kimi K2 и др. Рассматриваются такие аспекты, как MoE, MLA, GQA, sliding window attention, QK-Norm и другие инновации.
  [Читать далее](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)

- **Отладка в глубинах PyTorch: история одного бага**
  Разбор ошибки PyTorch с примерами из автоматического дифференцирования и CUDA-ядер.
  [Читать далее](https://elanapearl.github.io/blog/2025/the-bug-that-taught-me-pytorch/)
