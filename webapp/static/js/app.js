(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  function initializeTheme() {
    const root = document.documentElement;
    const button = $(".theme-toggle");
    const savedTheme = localStorage.getItem("dipvision-theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      root.dataset.theme = savedTheme;
    }
    const updateButton = () => {
      const light = root.dataset.theme === "light";
      button?.setAttribute("aria-label", light ? "Switch to dark theme" : "Switch to light theme");
      const icon = $(".theme-icon", button || document);
      if (icon) icon.textContent = light ? "☾" : "☼";
    };
    updateButton();
    button?.addEventListener("click", () => {
      root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
      localStorage.setItem("dipvision-theme", root.dataset.theme);
      updateButton();
    });
  }

  function initializeNavigation() {
    const button = $(".menu-toggle");
    const menu = $("#primary-navigation");
    if (!button || !menu) return;
    const closeMenu = () => {
      button.setAttribute("aria-expanded", "false");
      button.setAttribute("aria-label", "Open navigation menu");
      menu.classList.remove("is-open");
    };
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      button.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
      menu.classList.toggle("is-open", open);
    });
    $$("a", menu).forEach((link) => link.addEventListener("click", closeMenu));
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeMenu();
    });
  }

  function initializeMotion() {
    const elements = $$(".reveal");
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver((entries, currentObserver) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            currentObserver.unobserve(entry.target);
          }
        });
      }, { threshold: 0.12 });
      elements.forEach((element) => observer.observe(element));
    } else {
      elements.forEach((element) => element.classList.add("is-visible"));
    }

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    $$("[data-count]").forEach((element) => {
      const target = Number(element.dataset.count);
      if (!Number.isFinite(target)) return;
      if (reduceMotion) {
        element.textContent = String(target);
        return;
      }
      const duration = 900;
      const start = performance.now();
      const animate = (now) => {
        const progress = Math.min(1, (now - start) / duration);
        const eased = 1 - (1 - progress) ** 3;
        element.textContent = String(Math.round(target * eased));
        if (progress < 1) requestAnimationFrame(animate);
      };
      requestAnimationFrame(animate);
    });
  }

  function initializeDetector() {
    const input = $("#image-input");
    const zone = $("#upload-zone");
    const select = $("#dataset-select");
    const button = $("#analyze-button");
    if (!input || !zone || !select || !button) return;

    const previewWrap = $("#preview-wrap");
    const preview = $("#image-preview");
    const previewName = $("#preview-name");
    const formMessage = $("#form-message");
    const readiness = $("#model-readiness");
    const profileSuggestionText = $("#profile-suggestion-text");
    const applyProfileSuggestion = $("#apply-profile-suggestion");
    const patchCanvas = $("#patch-heatmap-canvas");
    const resultPanel = $("#result-panel");
    const loadingPanel = $("#result-loading");
    const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp"]);
    const historyKey = "signalsight-detector-history";
    let selectedFile = null;
    let previewUrl = null;
    let lastResult = null;
    let latestImages = null;
    let currentSensitivity = "balanced";
    let renderedTab = "patch";
    let suggestedProfileId = null;

    const selectedModelIsReady = () => {
      const option = select.selectedOptions[0];
      return Boolean(option && option.dataset.trained === "true");
    };
    const updateProfileStatus = () => {
      const option = select.selectedOptions[0];
      if (!option) return;
      const trained = option.dataset.trained === "true";
      const command = option.dataset.trainingCommand || `python main.py train --dataset ${option.value}`;
      readiness.classList.toggle("is-ready", trained);
      readiness.classList.toggle("is-pending", !trained);
      $("#model-status-label").textContent = trained ? "Model ready" : "Not trained";
      $("#model-hint").textContent = trained
        ? option.dataset.availabilityReason || "This profile is ready for analysis."
        : option.dataset.availabilityReason || "Train this profile before analyzing images.";
      $("#training-command").textContent = trained ? "" : command;
      $("#training-command").hidden = trained;
      $("#readiness-tag").textContent = trained ? "READY" : "NOT TRAINED";
      $("#profile-description").textContent = option.dataset.profileDescription || "";
      updateButton();
    };
    const updateButton = () => {
      button.disabled = !selectedFile || !selectedModelIsReady() || button.classList.contains("is-loading");
    };
    const resetReport = () => {
      lastResult = null;
      latestImages = null;
      resultPanel.hidden = true;
      resultPanel.setAttribute("aria-busy", "false");
      $("#result-placeholder").hidden = false;
      $("#dip-analysis-section").classList.remove("has-result");
      $("#analysis-image").hidden = true;
      $("#analysis-empty").hidden = false;
      patchCanvas.hidden = true;
      $("#group-score-chart").hidden = true;
      $("#tab-groups").hidden = true;
    };
    const suggestProfile = async (file) => {
      suggestedProfileId = null;
      applyProfileSuggestion.hidden = true;
      profileSuggestionText.textContent = "Reading image dimensions for an optional profile suggestion…";
      const image = new Image();
      const objectUrl = URL.createObjectURL(file);
      image.src = objectUrl;
      try {
        await image.decode();
      } catch {
        profileSuggestionText.textContent = "Could not read image dimensions for a profile suggestion.";
        URL.revokeObjectURL(objectUrl);
        return;
      }
      URL.revokeObjectURL(objectUrl);
      if (selectedFile !== file) return;
      const shortEdge = Math.min(image.naturalWidth, image.naturalHeight);
      const aspectRatio = Math.max(image.naturalWidth, image.naturalHeight) / shortEdge;
      if (shortEdge < 32) {
        profileSuggestionText.textContent = "This image is smaller than every profile's minimum input size; no profile is suggested because upscaling is disabled.";
        return;
      }
      const profileId = shortEdge < 128
        ? "cifake"
        : shortEdge < 256 || aspectRatio > 1.6
          ? "biggan"
          : "highres_faces";
      const option = Array.from(select.options).find((candidate) => candidate.value === profileId);
      if (!option) {
        profileSuggestionText.textContent = "No matching profile is registered for this image size.";
        return;
      }
      suggestedProfileId = profileId;
      const framingNote = aspectRatio > 1.6
        ? ` The ${aspectRatio.toFixed(1)}:1 aspect ratio makes a center crop less representative.`
        : "";
      profileSuggestionText.textContent = `Auto-suggest: ${option.textContent.trim()} based on ${image.naturalWidth}×${image.naturalHeight} dimensions only; image content is not classified.${framingNote} Your selected profile will not change automatically.`;
      applyProfileSuggestion.hidden = false;
    };
    const setFile = (file) => {
      formMessage.textContent = "";
      if (!file) return;
      if (!allowedTypes.has(file.type) || file.size > 10 * 1024 * 1024) {
        selectedFile = null;
        input.value = "";
        resetReport();
        updateButton();
        formMessage.textContent = file.size > 10 * 1024 * 1024
          ? "This image is larger than 10 MB. Choose a smaller file."
          : "We couldn't read that file type. Choose a JPEG, PNG, WebP or BMP image.";
        return;
      }
      selectedFile = file;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(file);
      preview.src = previewUrl;
      preview.alt = `Preview of ${file.name}`;
      previewName.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
      previewWrap.hidden = false;
      resetReport();
      suggestProfile(file);
      updateButton();
    };
    const clearPreview = () => {
      selectedFile = null;
      input.value = "";
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = null;
      preview.removeAttribute("src");
      previewWrap.hidden = true;
      suggestedProfileId = null;
      applyProfileSuggestion.hidden = true;
      profileSuggestionText.textContent = "Upload an image for a dimension-based suggestion. The selected profile will not change automatically.";
      formMessage.textContent = "";
      loadingPanel.hidden = true;
      resetReport();
      updateButton();
    };

    input.addEventListener("change", () => setFile(input.files?.[0]));
    $("#clear-image")?.addEventListener("click", clearPreview);
    select.addEventListener("change", () => {
      updateProfileStatus();
      resetReport();
    });
    applyProfileSuggestion.addEventListener("click", () => {
      if (!suggestedProfileId) return;
      select.value = suggestedProfileId;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    $$(".sensitivity-option").forEach((option) => {
      option.addEventListener("click", async () => {
        currentSensitivity = option.dataset.sensitivity || "balanced";
        $$(".sensitivity-option").forEach((buttonOption) => {
          const active = buttonOption === option;
          buttonOption.classList.toggle("is-selected", active);
          buttonOption.setAttribute("aria-pressed", String(active));
        });
        if (lastResult) await renderReport(lastResult);
      });
    });
    zone.addEventListener("dragover", (event) => {
      event.preventDefault();
      zone.classList.add("dragover");
    });
    ["dragleave", "drop"].forEach((eventName) => {
      zone.addEventListener(eventName, (event) => {
        event.preventDefault();
        zone.classList.remove("dragover");
      });
    });
    zone.addEventListener("drop", (event) => setFile(event.dataTransfer?.files?.[0]));
    zone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        input.click();
      }
    });

    const viewCopy = {
      patch: {
        kicker: "PATCH-LEVEL VIEW",
        title: "Overlapping crop scores",
        description: "Color shows coarse patch probability estimates, not a causal explanation.",
        lookFor: "Differences between regions; each patch is a separate model-sized input.",
      },
      fft: {
        kicker: "FREQUENCY DOMAIN",
        title: "FFT magnitude spectrum",
        description: "A visual summary of spatial-frequency strength in the analyzed image.",
        lookFor: "Broad versus fine-frequency structure; this is a visual aid, not proof.",
        image: "fft_spectrum",
        alt: "Log magnitude of the centered two-dimensional Fourier transform",
      },
      radial: {
        kicker: "RADIAL FREQUENCY",
        title: "Radial power vs training averages",
        description: "The analyzed curve is compared with saved real and AI training-set averages.",
        lookFor: "Relative curve shape; overlap or separation is not a causal explanation.",
        image: "radial_power_spectrum",
        alt: "Radial mean log-power spectrum",
      },
      noise: {
        kicker: "SPATIAL FILTERING",
        title: "Denoising residual",
        description: "The map shows differences left after wavelet denoising.",
        lookFor: "Residual statistics and broad texture; compression also changes this view.",
        image: "noise_residual",
        alt: "Absolute difference between the image and its wavelet-denoised estimate",
      },
      wavelet: {
        kicker: "MULTI-SCALE ANALYSIS",
        title: "Wavelet subbands",
        description: "Approximation and directional bands summarize detail at multiple scales.",
        lookFor: "Horizontal, vertical and diagonal patterns; this view is supplementary.",
        image: "wavelet_subbands",
        alt: "Tiled approximation and detail subbands from a two-dimensional wavelet transform",
      },
      lbp: {
        kicker: "LOCAL TEXTURE",
        title: "Uniform LBP map",
        description: "Local Binary Patterns encode comparisons between neighboring pixels.",
        lookFor: "Repeated local patterns; natural texture and resizing can both affect them.",
        image: "lbp_map",
        alt: "Local Binary Pattern code map",
      },
      edge: {
        kicker: "EDGE & GRADIENT",
        title: "Canny edge map",
        description: "The map highlights contours and sharp intensity transitions.",
        lookFor: "Edge density and continuity; sharpening and compression also influence edges.",
        image: "edge_map",
        alt: "Canny edge detector output",
      },
      ela: {
        kicker: "COMPRESSION VISUAL AID",
        title: "Error Level Analysis",
        description: "The image is compared with a JPEG quality-90 round-trip.",
        lookFor: "Uneven residuals are not proof of editing; image history and encoding vary.",
        image: "ela_map",
        alt: "JPEG recompression residual visual aid",
      },
      groups: {
        kicker: "FEATURE-GROUP PERMUTATION",
        title: "Validation-set permutation importance",
        description: "Each bar shows the ROC-AUC drop when one feature group is shuffled across cached validation rows.",
        lookFor: "Larger drops indicate stronger model reliance on that group; this is indicative, not causal.",
      },
    };
    const featureGroupLabel = (group) => ({
      frequency: "Frequency",
      fft: "Frequency",
      noise: "Noise",
      wavelet: "Wavelet",
      texture: "Texture",
      edge: "Edge",
      color: "Color",
    }[String(group).toLowerCase()] || String(group));

    const renderFeatureFindings = (payload) => {
      const list = $("#feature-findings");
      list.replaceChildren();
      const scores = Array.isArray(payload.feature_group_scores)
        ? payload.feature_group_scores.filter(
          (item) => item.method === "validation_group_permutation_roc_auc",
        )
        : [];
      const findings = scores.slice(0, 3).map((item) => {
        const score = Number(item.score);
        const detail = score >= 0
          ? `shuffling it reduced validation ROC-AUC by ${score.toFixed(3)}`
          : `shuffling it increased validation ROC-AUC by ${Math.abs(score).toFixed(3)}`;
        return `${featureGroupLabel(item.group)} measurements: ${detail}.`;
      });
      if (findings.length < 3) {
        const summary = payload.feature_summary || {};
        Object.entries(summary)
          .filter(([group]) => !scores.some((item) => item.group === group))
          .slice(0, 3 - findings.length)
          .forEach(([group, values]) => {
            findings.push(
              `${featureGroupLabel(group)} features: ${Number(values.feature_count || 0)} measurements were included in the model input.`,
            );
          });
      }
      const unavailableFindings = payload.input_method === "CNN RGB pixels"
        ? [
          "The classifier used RGB pixel values rather than grouped classical features.",
          "No validation-set permutation ranking is available for this CNN baseline.",
          "The visual aids are supplementary and do not explain the classifier's decision.",
        ]
        : [
          "No saved validation-set permutation ranking is available for this model.",
          "The feature summary describes measurements, not causal evidence.",
          "Retraining the classical profile saves validation-set group permutation scores.",
        ];
      while (findings.length < 3) {
        findings.push(unavailableFindings[findings.length]);
      }
      findings.slice(0, 3).forEach((finding) => {
        const item = document.createElement("li");
        item.textContent = finding;
        list.append(item);
      });
    };

    const drawPatchOverlay = async (payload) => {
      if (!selectedFile || !payload?.patch_analysis?.patches?.length) return;
      try {
        await preview.decode();
      } catch {
        return;
      }
      const source = payload.source_size;
      const scale = Math.min(1, 1200 / source.width, 1200 / source.height);
      patchCanvas.width = Math.max(1, Math.round(source.width * scale));
      patchCanvas.height = Math.max(1, Math.round(source.height * scale));
      const context = patchCanvas.getContext("2d");
      context.clearRect(0, 0, patchCanvas.width, patchCanvas.height);
      context.drawImage(preview, 0, 0, patchCanvas.width, patchCanvas.height);
      context.globalAlpha = Number($("#heatmap-opacity").value) / 100;
      payload.patch_analysis.patches.forEach((patch) => {
        const probability = Math.max(0, Math.min(1, patch.fake_probability));
        const red = Math.round(30 + 225 * probability);
        const blue = Math.round(230 * (1 - probability));
        context.fillStyle = `rgb(${red}, 55, ${blue})`;
        context.fillRect(
          patch.x * scale,
          patch.y * scale,
          patch.width * scale,
          patch.height * scale,
        );
      });
      context.globalAlpha = 1;
      patchCanvas.hidden = false;
    };
    const renderFeatureGroupScores = (scores) => {
      const chart = $("#group-score-chart");
      chart.replaceChildren();
      const supportedScores = (scores || []).filter(
        (item) => item.method === "validation_group_permutation_roc_auc",
      );
      const maximum = Math.max(
        ...supportedScores.map((item) => Math.abs(Number(item.score))),
        1e-8,
      );
      supportedScores.forEach((item) => {
        const row = document.createElement("div");
        row.className = "group-score-row";
        const label = document.createElement("span");
        label.textContent = featureGroupLabel(item.group);
        const track = document.createElement("span");
        track.className = "group-score-track";
        const fill = document.createElement("i");
        const score = Number(item.score);
        fill.style.width = `${Math.max(1, Math.abs(score) / maximum * 100)}%`;
        fill.classList.toggle("is-negative", score < 0);
        track.append(fill);
        const value = document.createElement("strong");
        value.textContent = `${score >= 0 ? "+" : ""}${score.toFixed(3)}`;
        value.title = `Mean validation ROC-AUC drop; standard deviation ${Number(item.score_std || 0).toFixed(3)} across ${item.repeats || "?"} repeats.`;
        row.append(label, track, value);
        chart.append(row);
      });
      chart.hidden = false;
    };
    const drawAnalyzedInput = async (payload) => {
      await preview.decode();
      const sourceSize = payload.source_size || {};
      const width = Number(sourceSize.width || preview.naturalWidth);
      const height = Number(sourceSize.height || preview.naturalHeight);
      const scale = Math.min(1, 520 / width, 260 / height);
      const canvas = $("#original-region-canvas");
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(preview, 0, 0, canvas.width, canvas.height);
      const region = payload.analysis_region || {};
      const bounds = region.crop_bounds;
      if (bounds) {
        context.fillStyle = "rgba(251, 191, 36, 0.1)";
        context.strokeStyle = "#fbbf24";
        context.lineWidth = Math.max(2, 2 / scale);
        context.fillRect(
          bounds.x * scale,
          bounds.y * scale,
          bounds.width * scale,
          bounds.height * scale,
        );
        context.strokeRect(
          bounds.x * scale,
          bounds.y * scale,
          bounds.width * scale,
          bounds.height * scale,
        );
        canvas.setAttribute(
          "aria-label",
          `Original image with analyzed crop marked: ${region.description || "model crop"}`,
        );
      } else {
        canvas.setAttribute("aria-label", region.description || "Whole image used by the model");
      }
      $("#region-overlay-label").textContent = region.description || "Analyzed image region unavailable.";
      const inputImage = $("#model-input-image");
      const encodedInput = payload.images?.model_input;
      if (encodedInput) {
        inputImage.src = `data:image/png;base64,${encodedInput}`;
        const inputSize = region.model_input_size || {};
        $("#model-input-size").textContent = `${inputSize.width || payload.model_crop_size}×${inputSize.height || payload.model_crop_size} pixels`;
      } else {
        inputImage.removeAttribute("src");
        $("#model-input-size").textContent = "Processed input preview unavailable.";
      }
    };
    const activateTab = async (name) => {
      $$(".analysis-tab").forEach((tab) => {
        const active = tab.dataset.tab === name;
        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
      });
      const copy = viewCopy[name];
      if (!copy) return;
      $("#analysis-panel").setAttribute("aria-labelledby", `tab-${name}`);
      renderedTab = name;
      $("#view-kicker").textContent = copy.kicker;
      $("#view-title").textContent = copy.title;
      $("#view-description").textContent = copy.description;
      $("#view-look-for").textContent = copy.lookFor;
      const image = $("#analysis-image");
      const skeleton = $("#analysis-skeleton");
      const empty = $("#analysis-empty");
      const groupChart = $("#group-score-chart");
      patchCanvas.hidden = true;
      groupChart.hidden = true;
      image.hidden = true;
      empty.hidden = Boolean(lastResult);
      $("#heatmap-opacity").closest("label").hidden = name !== "patch";
      if (!lastResult) {
        skeleton.hidden = true;
        empty.hidden = false;
        return;
      }
      if (name === "patch") {
        skeleton.hidden = true;
        await drawPatchOverlay(lastResult);
      } else if (name === "groups") {
        skeleton.hidden = true;
        renderFeatureGroupScores(lastResult.feature_group_scores);
      } else if (copy.image && latestImages?.[copy.image]) {
        image.src = `data:image/png;base64,${latestImages[copy.image]}`;
        image.alt = copy.alt;
        image.classList.toggle("analysis-pixel-map", name !== "radial");
        image.hidden = false;
        skeleton.hidden = true;
      } else {
        skeleton.hidden = true;
        empty.hidden = false;
        empty.textContent = `The ${copy.title.toLowerCase()} visual aid is not available for this report.`;
      }
      const evidence = lastResult.evidence_stats || {};
      if (name === "noise" && evidence.noise_residual) {
        const stats = evidence.noise_residual;
        $("#evidence-stats").textContent = `Residual mean ${stats.mean.toFixed(4)} · standard deviation ${stats.std.toFixed(4)} · max ${stats.max.toFixed(4)}.`;
      } else if (name === "ela" && evidence.ela) {
        const stats = evidence.ela;
        $("#evidence-stats").textContent = `ELA residual mean ${stats.mean.toFixed(2)} · standard deviation ${stats.std.toFixed(2)} · max ${stats.max.toFixed(0)} (0–255).`;
      } else if (name === "radial") {
        $("#evidence-stats").textContent = lastResult.radial_reference_available
          ? "Training-set real/fake average curves are overlaid."
          : "No saved training-set spectral reference is available for this model yet.";
      } else {
        $("#evidence-stats").textContent = name === "patch"
          ? "Coarse patch scores are visual aids, not causal explanations."
          : "";
      }
    };
    $$(".analysis-tab").forEach((tab) => {
      tab.addEventListener("click", () => activateTab(tab.dataset.tab));
      tab.addEventListener("keydown", (event) => {
        if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
        event.preventDefault();
        const tabs = $$(".analysis-tab").filter((candidate) => !candidate.hidden);
        const index = tabs.indexOf(tab);
        if (index < 0 || !tabs.length) return;
        const direction = event.key === "ArrowRight" ? 1 : -1;
        const next = tabs[(index + direction + tabs.length) % tabs.length];
        next.focus();
        next.click();
      });
    });

    const renderReport = async (payload) => {
      const probability = Number(payload.fake_probability ?? payload.probability);
      const thresholds = payload.thresholds || {};
      const threshold = Number(thresholds[currentSensitivity] ?? payload.decision_threshold ?? 0.5);
      const margin = Number(payload.inconclusive_margin ?? 0.1);
      const lower = Math.max(0, threshold - margin);
      const upper = Math.min(1, threshold + margin);
      const verdictGuardrail = payload.verdict_guardrail;
      const state = verdictGuardrail?.force_inconclusive
        ? "inconclusive"
        : probability < lower
          ? "likely_real"
          : probability > upper
            ? "likely_ai_generated"
            : "inconclusive";
      const verdictText = state === "likely_real" ? "Likely Real" : state === "likely_ai_generated" ? "Likely AI-Generated" : "Inconclusive";
      const formatPercent = (value) => `${(value * 100).toFixed(1).replace(/\.0$/, "")}%`;
      const percent = probability * 100;
      const percentText = formatPercent(probability);
      const thresholdText = formatPercent(threshold);
      const auditGuarded = Boolean(verdictGuardrail?.force_inconclusive);
      const verdict = $("#verdict-text");
      verdict.textContent = verdictText;
      verdict.classList.toggle("is-fake", state === "likely_ai_generated");
      verdict.classList.toggle("is-inconclusive", state === "inconclusive");
      $("#verdict-label").textContent = auditGuarded
        ? "UNVALIDATED MODEL SCORE"
        : "CALIBRATED ESTIMATE";
      const decisionDescription = auditGuarded
        ? verdictGuardrail.reason || "The profile audit has not passed, so no categorical verdict is available."
        : state === "likely_real"
          ? `It is below the decision threshold of ${thresholdText}, so this estimate is Likely Real.`
          : state === "likely_ai_generated"
            ? `It is above the decision threshold of ${thresholdText}, so it would be flagged as Likely AI-Generated.`
            : `It falls within the inconclusive band from ${formatPercent(lower)} to ${formatPercent(upper)}, so this estimate is Inconclusive.`;
      $("#verdict-description").textContent = auditGuarded
        ? `Unvalidated model score: ${percentText}. Do not interpret this as an AI-generation probability. ${decisionDescription}`
        : `The model estimates a ${percentText} chance this image is AI-generated. ${decisionDescription}`;
      $("#disclaimer").textContent = payload.disclaimer || "Statistical estimate from image signal analysis, not proof of authenticity.";
      $("#confidence-value").textContent = percentText;
      $("#probability-value").textContent = percentText;
      $("#probability-value-label").textContent = auditGuarded
        ? "Unvalidated model score · not a probability"
        : "Estimated probability of AI generation";
      $("#confidence-label").textContent = auditGuarded
        ? "Unvalidated model score"
        : "AI-generation probability";
      $("#probability-scale-title").textContent = auditGuarded
        ? "RAW MODEL SCORE SCALE"
        : "PROBABILITY SCALE";
      $("#probability-fill").style.width = `${percent}%`;
      $("#probability-threshold").style.left = `${threshold * 100}%`;
      $("#probability-margin").style.left = `${lower * 100}%`;
      $("#probability-margin").style.width = `${(upper - lower) * 100}%`;
      $("#probability-threshold").hidden = auditGuarded;
      $("#probability-margin").hidden = auditGuarded;
      $("#probability-threshold-label").hidden = auditGuarded;
      $("#threshold-caption").textContent = auditGuarded
        ? `Threshold withheld: audit ${verdictGuardrail.status || "not passed"}`
        : `Inconclusive band: ${formatPercent(lower)}–${formatPercent(upper)}`;
      const thresholdLabel = $("#probability-threshold-label");
      thresholdLabel.textContent = `Decision threshold ${thresholdText}`;
      thresholdLabel.style.left = `${threshold * 100}%`;
      thresholdLabel.style.transform = threshold < 0.15
        ? "translateX(0)"
        : threshold > 0.85
          ? "translateX(-100%)"
          : "translateX(-50%)";
      const gauge = $("#confidence-gauge");
      gauge.classList.toggle("is-audit-guarded", auditGuarded);
      $("#result-panel").classList.toggle("is-audit-guarded", auditGuarded);
      $("#probability-track").setAttribute(
        "aria-label",
        auditGuarded
          ? "Unvalidated model score scale; the profile audit has failed"
          : "Probability with decision threshold and inconclusive band",
      );
      gauge.style.setProperty("--gauge-angle", `${probability * 360}deg`);
      gauge.style.setProperty("--threshold-angle", `${threshold * 360}deg`);
      gauge.setAttribute("aria-valuemin", "0");
      gauge.setAttribute("aria-valuemax", "100");
      gauge.setAttribute("aria-valuenow", percent.toFixed(1));
      gauge.setAttribute(
        "aria-label",
        auditGuarded
          ? `Unvalidated model score: ${percentText}; no categorical verdict is available`
          : `Estimated probability of AI generation: ${percentText}; decision threshold ${thresholdText}`,
      );

      const imageInfo = payload.image_info || {};
      const resolution = imageInfo.original_resolution || payload.source_size || {};
      $("#report-file-name").textContent = imageInfo.file_name || selectedFile?.name || "Uploaded image";
      $("#report-resolution").textContent = `${resolution.width || "—"} × ${resolution.height || "—"} px`;
      const format = imageInfo.format || selectedFile?.type?.split("/")[1]?.toUpperCase() || "—";
      const bytes = Number(imageInfo.size_bytes ?? selectedFile?.size ?? 0);
      $("#report-file-size").textContent = `${String(format).toUpperCase()} · ${bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / (1024 * 1024)).toFixed(2)} MB`}`;
      $("#report-analysis-region").textContent = payload.analysis_region?.description || "Model input region unavailable.";
      $("#result-model").textContent = `${payload.model} · ${payload.dataset_id} · ${payload.model_type}`;
      $("#report-model-details").textContent = `${payload.model_type === "classical_ml" ? "Classical DIP model" : "Deep learning baseline"} · ${payload.model_crop_size}px`;
      $("#model-input-note").textContent = payload.input_method === "CNN RGB pixels"
        ? "The selected classifier uses RGB pixels; DIP views are supplementary visual aids."
        : "Classifier input: handcrafted DIP feature vector; visual aids are not causal explanations.";

      const reliability = payload.reliability || { level: "Low", warnings: [] };
      const level = $("#reliability-level");
      level.textContent = reliability.level || "—";
      level.className = `reliability-level reliability-${String(reliability.level).toLowerCase()}`;
      $("#reliability-reason").textContent = reliability.reason || "Reliability checks are not available for this result.";
      const chips = $("#reliability-chips");
      chips.replaceChildren();
      (reliability.warnings || []).forEach((warning) => {
        const item = document.createElement("li");
        const severity = ["medium", "high"].includes(warning.severity)
          ? warning.severity
          : "info";
        item.className = `reliability-chip severity-${severity}`;
        item.title = warning.explanation;
        item.setAttribute("aria-label", `${warning.title}: ${warning.explanation}`);
        const title = document.createElement("strong");
        title.textContent = warning.title;
        item.append(title);
        chips.append(item);
      });

      const patches = payload.patch_analysis || {};
      const aiVoteCount = Array.isArray(patches.patches)
        ? patches.patches.filter((patch) => Number(patch.fake_probability) >= threshold).length
        : Number(patches.ai_vote_count || 0);
      $("#patch-vote-summary").textContent = patches.patch_count
        ? `${patches.patch_count} patches scored · mean ${formatPercent(patches.mean_fake_probability)} · standard deviation ${formatPercent(patches.std_fake_probability)} · ${aiVoteCount} of ${patches.patch_count} patches voted AI above the selected threshold.`
        : "Patch voting is unavailable for this model.";
      const histogram = $("#patch-score-histogram");
      histogram.replaceChildren();
      const histogramBins = patches.histogram || [];
      const maxCount = Math.max(1, ...histogramBins.map((item) => Number(item.count)));
      histogramBins.forEach((bin) => {
        const bar = document.createElement("span");
        bar.style.height = `${Math.max(3, Number(bin.count) / maxCount * 100)}%`;
        bar.title = `${Math.round(bin.bin_start * 100)}–${Math.round(bin.bin_end * 100)}%: ${bin.count} patches`;
        histogram.append(bar);
      });

      const groupScores = Array.isArray(payload.feature_group_scores)
        ? payload.feature_group_scores.filter(
          (item) => item.method === "validation_group_permutation_roc_auc",
        )
        : [];
      $("#tab-groups").hidden = payload.model_type !== "classical_ml" || !groupScores.length;
      if ($("#tab-groups").hidden && renderedTab === "groups") renderedTab = "patch";
      renderFeatureFindings(payload);

      const performance = payload.model_performance || {};
      if (performance.accuracy == null) {
        $("#profile-performance").textContent = "Benchmark metrics unavailable";
      } else {
        const accuracy = (Number(performance.accuracy) * 100).toFixed(1);
        const recall = performance.fake_recall == null ? "—" : `${(Number(performance.fake_recall) * 100).toFixed(1)}%`;
        $("#profile-performance").textContent = `Accuracy ${accuracy}% · fake recall ${recall}`;
      }
      $("#profile-protocol").textContent = performance.protocol_label
        ? `Protocol: ${performance.protocol_label}`
        : "Protocol label unavailable";

      latestImages = payload.images || {};
      $("#result-placeholder").hidden = true;
      loadingPanel.hidden = true;
      resultPanel.hidden = false;
      resultPanel.setAttribute("aria-busy", "false");
      $("#dip-analysis-section").classList.add("has-result");
      $("#analysis-empty").hidden = true;
      await drawAnalyzedInput(payload);
      await activateTab(renderedTab);
    };

    button.addEventListener("click", async () => {
      if (!selectedFile || !selectedModelIsReady()) return;
      button.disabled = true;
      button.classList.add("is-loading");
      formMessage.textContent = "";
      resetReport();
      $("#result-placeholder").hidden = true;
      loadingPanel.hidden = false;
      resultPanel.setAttribute("aria-busy", "true");
      const formData = new FormData();
      formData.append("image", selectedFile);
      formData.append("dataset_id", select.value);
      formData.append("sensitivity", currentSensitivity);
      try {
        const response = await fetch("/api/predict", { method: "POST", body: formData });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "We couldn't analyze this image. Try another image or profile.");
        lastResult = payload;
        await renderReport(payload);
        $("#dip-analysis-section").scrollIntoView({ behavior: "smooth", block: "start" });
      } catch (error) {
        loadingPanel.hidden = true;
        resultPanel.setAttribute("aria-busy", "false");
        $("#result-placeholder").hidden = false;
        formMessage.textContent = error instanceof Error ? error.message : "We couldn't analyze this image. Please try again.";
      } finally {
        button.classList.remove("is-loading");
        updateButton();
      }
    });

    $("#heatmap-opacity").addEventListener("input", (event) => {
      $("#heatmap-opacity-value").textContent = `${event.target.value}%`;
      if (lastResult && renderedTab === "patch") drawPatchOverlay(lastResult);
    });
    $("#download-report").addEventListener("click", () => window.print());

    const readHistory = () => {
      try {
        const value = localStorage.getItem(historyKey);
        const items = value ? JSON.parse(value) : [];
        if (!Array.isArray(items)) throw new Error("Stored browser history is not a list.");
        return items;
      } catch {
        return null;
      }
    };
    const renderHistory = () => {
      const list = $("#history-list");
      list.replaceChildren();
      const items = readHistory();
      if (items === null) {
        const error = document.createElement("p");
        error.className = "history-empty";
        error.textContent = "Browser history is unavailable. You can clear it to reset the local list.";
        list.append(error);
        return;
      }
      if (!items.length) {
        const empty = document.createElement("p");
        empty.className = "history-empty";
        empty.textContent = "No saved analyses in this browser session.";
        list.append(empty);
        return;
      }
      items.forEach((item) => {
        const card = document.createElement("article");
        card.className = "history-item";
        const image = document.createElement("img");
        image.src = item.thumbnail;
        image.alt = "";
        const details = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = item.verdict;
        const metadata = document.createElement("span");
        metadata.textContent = `${item.file_name} · ${new Date(item.time).toLocaleString()}`;
        details.append(title, metadata);
        card.append(image, details);
        list.append(card);
      });
    };
    const createThumbnail = async () => {
      await preview.decode();
      const canvas = document.createElement("canvas");
      const scale = Math.min(1, 240 / preview.naturalWidth, 160 / preview.naturalHeight);
      canvas.width = Math.max(1, Math.round(preview.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(preview.naturalHeight * scale));
      canvas.getContext("2d").drawImage(preview, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/jpeg", 0.68);
    };
    $("#save-history").addEventListener("click", async () => {
      if (!lastResult || !selectedFile) return;
      try {
        const items = readHistory();
        if (items === null) throw new Error("Browser history could not be read. Clear it and try again.");
        const thumbnail = await createThumbnail();
        const entry = {
          thumbnail,
          verdict: $("#verdict-text").textContent,
          file_name: selectedFile.name,
          time: new Date().toISOString(),
        };
        localStorage.setItem(historyKey, JSON.stringify([entry, ...items].slice(0, 10)));
        renderHistory();
      } catch (error) {
        formMessage.textContent = error instanceof Error
          ? error.message
          : "Browser storage is full or unavailable. Clear saved history and try again.";
      }
    });
    $("#clear-history").addEventListener("click", () => {
      try {
        localStorage.removeItem(historyKey);
        renderHistory();
      } catch {
        $("#history-list").textContent = "Browser storage could not be cleared.";
      }
    });
    activateTab("patch");
    renderHistory();
    updateProfileStatus();
  }

  function initializeDipLab() {
    const input = $("#dip-image-input");
    const operation = $("#dip-operation");
    const button = $("#dip-run");
    if (!input || !operation || !button) return;

    const message = $("#dip-message");
    const preview = $("#dip-original");
    const output = $("#dip-output");
    let selectedFile = null;
    let previewUrl = null;
    const parameters = {
      kernel: $("[data-param='kernel']"),
      frequency: $("[data-param='frequency']"),
      wavelet: $("[data-param='wavelet']"),
      canny: $("[data-param='canny']"),
      denoise: $("[data-param='denoise']"),
    };
    const isFft = () => operation.value.startsWith("fft_");
    const updateControls = () => {
      const spatial = ["gaussian", "median", "bilateral"].includes(operation.value);
      parameters.kernel.hidden = !spatial;
      parameters.frequency.hidden = !isFft();
      parameters.wavelet.hidden = operation.value !== "wavelet";
      parameters.canny.hidden = operation.value !== "canny";
      parameters.denoise.hidden = operation.value !== "nlm_denoise";
      const kernel = $("#dip-kernel");
      kernel.min = operation.value === "median" ? "3" : "1";
      if (Number(kernel.value) < Number(kernel.min)) kernel.value = kernel.min;
      $("#dip-kernel-value").value = kernel.value;
      button.disabled = !selectedFile;
    };
    const updateValues = () => {
      $("#dip-kernel-value").value = $("#dip-kernel").value;
      $("#dip-low-value").value = Number($("#dip-low-cut").value).toFixed(2);
      $("#dip-high-value").value = Number($("#dip-high-cut").value).toFixed(2);
      $("#dip-wavelet-value").value = $("#dip-wavelet-level").value;
      $("#dip-canny-low-value").value = $("#dip-canny-low").value;
      $("#dip-canny-high-value").value = $("#dip-canny-high").value;
      $("#dip-denoise-strength-value").value = $("#dip-denoise-strength").value;
    };
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      message.textContent = "";
      if (!file) return;
      if (!["image/jpeg", "image/png", "image/webp", "image/bmp"].includes(file.type) || file.size > 10 * 1024 * 1024) {
        selectedFile = null;
        input.value = "";
        button.disabled = true;
        message.textContent = file.size > 10 * 1024 * 1024
          ? "Image exceeds the 10 MB upload limit."
          : "Choose a JPEG, PNG, WebP or BMP image.";
        input.value = "";
        return;
      }
      selectedFile = file;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(file);
      preview.src = previewUrl;
      $("#dip-empty").hidden = true;
      $("#dip-result-title").textContent = file.name;
      output.hidden = true;
      $("#dip-mask-figure").hidden = true;
      $("#dip-histogram-wrap").hidden = true;
      updateControls();
    });
    operation.addEventListener("change", updateControls);
    ["dip-kernel", "dip-wavelet-level", "dip-denoise-strength"]
      .forEach((id) => $(`#${id}`).addEventListener("input", updateValues));
    $("#dip-low-cut").addEventListener("input", () => {
      if (Number($("#dip-low-cut").value) >= Number($("#dip-high-cut").value)) {
        $("#dip-high-cut").value = Math.min(0.5, Number($("#dip-low-cut").value) + 0.01).toFixed(2);
      }
      updateValues();
    });
    $("#dip-high-cut").addEventListener("input", () => {
      if (Number($("#dip-high-cut").value) <= Number($("#dip-low-cut").value)) {
        $("#dip-low-cut").value = Math.max(0.02, Number($("#dip-high-cut").value) - 0.01).toFixed(2);
      }
      updateValues();
    });
    $("#dip-canny-low").addEventListener("input", () => {
      if (Number($("#dip-canny-low").value) >= Number($("#dip-canny-high").value)) {
        $("#dip-canny-high").value = String(Math.min(255, Number($("#dip-canny-low").value) + 1));
      }
      updateValues();
    });
    $("#dip-canny-high").addEventListener("input", () => {
      if (Number($("#dip-canny-high").value) <= Number($("#dip-canny-low").value)) {
        $("#dip-canny-low").value = String(Math.max(0, Number($("#dip-canny-high").value) - 1));
      }
      updateValues();
    });

    const drawHistogram = (before, after) => {
      const canvas = $("#dip-histogram");
      const bounds = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(bounds.width * ratio));
      canvas.height = Math.max(1, Math.round(220 * ratio));
      const context = canvas.getContext("2d");
      context.scale(ratio, ratio);
      const width = bounds.width;
      const height = 220;
      const maximum = Math.max(...before, ...after, 1);
      context.clearRect(0, 0, width, height);
      [[before, "#818cf8"], [after, "#22d3ee"]].forEach(([values, color]) => {
        context.beginPath();
        context.strokeStyle = color;
        context.lineWidth = 1.5;
        values.forEach((value, index) => {
          const x = (index / (values.length - 1)) * width;
          const y = height - (value / maximum) * (height - 12) - 5;
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        });
        context.stroke();
      });
    };

    button.addEventListener("click", async () => {
      if (!selectedFile) return;
      button.disabled = true;
      button.classList.add("is-loading");
      message.textContent = "Applying operation…";
      const formData = new FormData();
      formData.append("image", selectedFile);
      formData.append("operation", operation.value);
      formData.append("kernel_size", $("#dip-kernel").value);
      formData.append("canny_low", $("#dip-canny-low").value);
      formData.append("canny_high", $("#dip-canny-high").value);
      formData.append("low_cut", $("#dip-low-cut").value);
      formData.append("high_cut", $("#dip-high-cut").value);
      formData.append("wavelet_level", $("#dip-wavelet-level").value);
      formData.append("denoise_strength", $("#dip-denoise-strength").value);
      try {
        const response = await fetch("/api/dip-lab", { method: "POST", body: formData });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "DIP operation failed.");
        output.src = `data:image/png;base64,${payload.image_png}`;
        output.hidden = false;
        $("#dip-result-title").textContent = operation.selectedOptions[0].textContent;
        $("#dip-dimensions").textContent = `${payload.dimensions.width} × ${payload.dimensions.height}px`;
        $("#dip-result-note").textContent = operation.value === "nlm_denoise"
          ? `Non-local means noise reduction at strength ${$("#dip-denoise-strength").value}. Higher strength removes more noise but may soften fine details.`
          : payload.frequency_units
            ? `FFT output after ${operation.selectedOptions[0].textContent.toLowerCase()}. The mask shows the radial frequencies retained by this filter.`
            : "The displayed output is a classical DIP transform of the selected image; it is not an authenticity prediction.";
        const maskFigure = $("#dip-mask-figure");
        if (payload.mask_png) {
          $("#dip-mask").src = `data:image/png;base64,${payload.mask_png}`;
          maskFigure.hidden = false;
        } else {
          maskFigure.hidden = true;
        }
        const histogramWrap = $("#dip-histogram-wrap");
        if (payload.histogram_before && payload.histogram_after) {
          histogramWrap.hidden = false;
          drawHistogram(payload.histogram_before, payload.histogram_after);
        } else {
          histogramWrap.hidden = true;
        }
        message.textContent = "Operation complete.";
      } catch (error) {
        message.textContent = error instanceof Error ? error.message : "DIP operation failed.";
      } finally {
        button.classList.remove("is-loading");
        updateControls();
      }
    });
    updateControls();
    updateValues();
  }

  function initializeAnalysis() {
    const selector = $("#analysis-dataset");
    if (!selector) return;
    const status = $("#analysis-status");
    const charts = {};
    const chartColors = ["#818cf8", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb7185", "#a78bfa"];
    const textColor = () => getComputedStyle(document.documentElement).getPropertyValue("--text-soft").trim();
    const gridColor = () => getComputedStyle(document.documentElement).getPropertyValue("--border").trim();
    const destroyCharts = () => Object.values(charts).forEach((chart) => chart?.destroy());
    const baseOptions = () => ({
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: textColor(), usePointStyle: true, boxWidth: 7, font: { family: "Inter", size: 10 } } },
        tooltip: { backgroundColor: "#111827", titleFont: { family: "Inter" }, bodyFont: { family: "JetBrains Mono" } },
      },
      scales: {
        x: { ticks: { color: textColor(), font: { size: 9 } }, grid: { color: gridColor() } },
        y: { ticks: { color: textColor(), font: { size: 9 } }, grid: { color: gridColor() }, min: 0, max: 1 },
      },
    });
    const formatPercent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
    const setStatus = (message, kind = "") => {
      status.className = `dashboard-status glass-card ${kind}`;
      $("span:last-child", status).textContent = message;
    };
    const drawAblation = (rows) => {
      const canvas = $("#ablation-chart");
      $("#ablation-empty").hidden = rows.length > 0;
      if (!rows.length) return;
      const groups = [...new Set(rows.map((row) => row.feature_group))];
      const datasetIds = [...new Set(rows.map((row) => row.dataset))];
      const datasets = datasetIds.map((datasetId, index) => ({
        label: `${datasetId} · ${rows.find((row) => row.dataset === datasetId)?.model || "model"}`,
        data: groups.map((group) => rows.find((row) => row.dataset === datasetId && row.feature_group === group)?.accuracy ?? null),
        backgroundColor: chartColors[index % chartColors.length],
        borderRadius: 5,
      }));
      charts.ablation = new Chart(canvas, {
        type: "bar",
        data: { labels: groups, datasets },
        options: { ...baseOptions(), scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, title: { display: true, text: "Accuracy", color: textColor() } } } },
      });
    };
    const drawRobustness = (rows, protocolLabel) => {
      const empty = $("#robustness-empty");
      empty.hidden = rows.length > 0;
      if (!rows.length) return;
      const protocol = protocolLabel || "protocol unavailable";
      $("#robustness-protocol").textContent = `Accuracy protocol: ${protocol}.`;
      const labels = {
        clean: "Clean",
        jpeg_q90: "JPEG Q90",
        jpeg_q70: "JPEG Q70",
        jpeg_q50: "JPEG Q50",
        gaussian_blur: "Blur",
        resize_75_percent: "Resize 75%",
        gaussian_noise: "Gaussian noise",
      };
      charts.robustness = new Chart($("#robustness-chart"), {
        type: "line",
        data: {
          labels: rows.map((row) => labels[row.condition] || row.condition),
          datasets: [
            { label: `Accuracy · ${protocol}`, data: rows.map((row) => Number(row.accuracy)), borderColor: "#818cf8", backgroundColor: "#818cf8", tension: 0.25, pointRadius: 3 },
            { label: "Fake recall", data: rows.map((row) => Number(row.fake_recall)), borderColor: "#22d3ee", backgroundColor: "#22d3ee", tension: 0.25, pointRadius: 3 },
          ],
        },
        options: { ...baseOptions(), scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, title: { display: true, text: "Score", color: textColor() } } } },
      });
    };
    const drawFrequency = (rows, protocolLabel) => {
      const empty = $("#frequency-empty");
      empty.hidden = rows.length > 0;
      if (!rows.length) return;
      const protocol = protocolLabel || "protocol unavailable";
      $("#frequency-protocol").textContent = `Accuracy protocol: ${protocol}.`;
      const labels = {
        clean: "Clean",
        fft_low_pass: "Low-pass",
        fft_high_pass: "High-pass",
        fft_band_pass: "Band-pass",
      };
      charts.frequency = new Chart($("#frequency-chart"), {
        type: "bar",
        data: {
          labels: rows.map((row) => labels[row.condition] || row.condition),
          datasets: [
            { label: `Accuracy · ${protocol}`, data: rows.map((row) => Number(row.accuracy)), backgroundColor: "#818cf8", borderRadius: 4 },
            { label: "Fake recall", data: rows.map((row) => Number(row.fake_recall)), backgroundColor: "#22d3ee", borderRadius: 4 },
          ],
        },
        options: { ...baseOptions(), scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, title: { display: true, text: "Score", color: textColor() } } } },
      });
    };
    const drawProvenance = (metrics, diagnostics, datasetId) => {
      $("#provenance-title").textContent = `${datasetId} · ${metrics.crop_size || "—"}px model crop`;
      $("#provenance-model").textContent = `${metrics.best_model || "Unknown"} (${metrics.model_type || "model"})`;
      $("#provenance-train").textContent = metrics.training_split || "Source not recorded";
      $("#provenance-training-count").textContent = String(metrics.training_sample_count ?? "—");
      $("#provenance-test").textContent = metrics.evaluation_split || "Saved held-out split";
      $("#provenance-count").textContent = String(metrics.test?.sample_count ?? metrics.test_sample_count ?? "—");
      const threshold = Number(metrics.decision_threshold);
      $("#provenance-threshold").textContent = Number.isFinite(threshold)
        ? `Balanced default cutoff ${Number(metrics.thresholds?.balanced ?? threshold).toFixed(3)}`
        : "Threshold not recorded";
      $("#confusion-protocol").textContent = `Confusion-matrix protocol: ${metrics.evaluation_split || "saved held-out split"}.`;
      $("#metric-protocol-warning").textContent = `Accuracy and recall in this panel use ${metrics.evaluation_split || "the saved held-out split"}. Other profile and robustness results may use different protocols; compare only with the labels shown.`;
      const diagnosticSource = diagnostics.evaluation_protocol === "official_test"
        ? "Official test folders"
        : diagnostics.evaluation_protocol === "internal_train_holdout"
          ? "Internal holdout from sampled training images"
          : "No robustness diagnostics generated";
      const diagnosticCount = diagnostics.sample_count
        ? ` (${diagnostics.sample_count} balanced images)`
        : "";
      $("#provenance-note").textContent = `Model metrics use ${metrics.evaluation_split || "the saved held-out split"}. Robustness and failure examples use ${diagnosticSource}${diagnosticCount}. These are benchmark results, not a history of user uploads; uploaded images are not retained.`;
    };
    const drawThresholdComparison = (metrics) => {
      const body = $("#threshold-comparison-body");
      body.replaceChildren();
      const points = [
        ["High recall · optional", metrics.test, metrics.thresholds?.high_recall ?? metrics.decision_threshold],
        ["Balanced · default", metrics.test_balanced, metrics.thresholds?.balanced],
      ];
      const available = points.filter(([, values]) => values?.confusion_matrix);
      if (!available.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 7;
        cell.className = "table-empty";
        cell.textContent = "Threshold comparison unavailable for this saved result.";
        row.append(cell);
        body.append(row);
        return;
      }
      available.forEach(([label, values, threshold]) => {
        const matrix = values.confusion_matrix;
        const realCount = Number(matrix[0][0]) + Number(matrix[0][1]);
        const fakeCount = Number(matrix[1][0]) + Number(matrix[1][1]);
        const falseAlarms = Number(matrix[0][1]);
        const missedGenerated = Number(matrix[1][0]);
        const row = document.createElement("tr");
        [
          label,
          Number.isFinite(Number(threshold)) ? Number(threshold).toFixed(4) : "—",
          formatPercent(values.accuracy),
          formatPercent(values.recall),
          `${falseAlarms.toLocaleString()} / ${realCount.toLocaleString()} (${formatPercent(realCount ? falseAlarms / realCount : 0)})`,
          `${missedGenerated.toLocaleString()} / ${fakeCount.toLocaleString()} (${formatPercent(fakeCount ? missedGenerated / fakeCount : 0)})`,
          metrics.evaluation_split || "saved held-out split",
        ].forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = String(value);
          row.append(cell);
        });
        body.append(row);
      });
    };
    const drawFailureGallery = (cases) => {
      const gallery = $("#failure-gallery");
      gallery.replaceChildren();
      if (!cases.length) {
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "Run diagnostics to generate held-out benchmark failure examples.";
        gallery.append(empty);
        return;
      }
      cases.forEach((item) => {
        const card = document.createElement("figure");
        card.className = "failure-case";
        const image = document.createElement("img");
        image.src = item.image;
        image.alt = `${item.type.replaceAll("_", " ")} benchmark example`;
        image.loading = "lazy";
        const caption = document.createElement("figcaption");
        caption.textContent = `${item.type.replaceAll("_", " ")} · actual ${item.actual} · AI score ${formatPercent(item.fake_probability)}`;
        card.append(image, caption);
        gallery.append(card);
      });
    };
    const drawResolution = (rows) => {
      if (!rows.length) return;
      const groups = [...new Set(rows.map((row) => row.feature_group))];
      const sizes = [...new Set(rows.map((row) => Number(row.crop_size)))].sort((a, b) => a - b);
      charts.resolution = new Chart($("#resolution-chart"), {
        type: "line",
        data: {
          labels: sizes,
          datasets: groups.map((group, index) => ({
            label: group,
            data: sizes.map((size) => rows.find((row) => row.feature_group === group && Number(row.crop_size) === size)?.accuracy ?? null),
            borderColor: chartColors[index % chartColors.length],
            backgroundColor: chartColors[index % chartColors.length],
            tension: 0.25,
            pointRadius: 3,
          })),
        },
        options: { ...baseOptions(), scales: { ...baseOptions().scales, x: { ...baseOptions().scales.x, title: { display: true, text: "Center crop (px)", color: textColor() } } } },
      });
    };
    const drawConfusion = (metrics) => {
      const matrix = metrics.test?.confusion_matrix;
      if (!matrix) return;
      const values = [matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]];
      charts.confusion = new Chart($("#confusion-chart"), {
        type: "bar",
        data: {
          labels: ["REAL → REAL", "REAL → AI", "AI → REAL", "AI → AI"],
          datasets: [{ data: values, backgroundColor: ["#22c55e", "#f43f5e", "#f43f5e", "#22c55e"], borderRadius: 5 }],
        },
        options: { ...baseOptions(), plugins: { ...baseOptions().plugins, legend: { display: false } }, scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, max: undefined, title: { display: true, text: "Image count", color: textColor() } } } },
      });
    };
    const drawRoc = (metrics) => {
      const curve = metrics.test?.roc_curve;
      if (!curve) return;
      $("#roc-score").textContent = `ROC-AUC ${(Number(metrics.test.roc_auc) * 100).toFixed(1)}%`;
      charts.roc = new Chart($("#roc-chart"), {
        type: "line",
        data: {
          datasets: [
            { label: "Classifier", data: curve.false_positive_rate.map((x, index) => ({ x, y: curve.true_positive_rate[index] })), borderColor: "#22d3ee", backgroundColor: "rgba(34, 211, 238, .12)", fill: true, pointRadius: 0, borderWidth: 2, tension: 0.1 },
            { label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: "#78839c", borderDash: [5, 5], pointRadius: 0, borderWidth: 1 },
          ],
        },
        options: {
          ...baseOptions(),
          parsing: false,
          scales: {
            x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False-positive rate", color: textColor() }, ticks: { color: textColor() }, grid: { color: gridColor() } },
            y: { min: 0, max: 1, title: { display: true, text: "True-positive rate", color: textColor() }, ticks: { color: textColor() }, grid: { color: gridColor() } },
          },
        },
      });
    };
    const drawImportance = (rows) => {
      if (!rows.length) return;
      const selected = rows.slice(0, 15).reverse();
      charts.importance = new Chart($("#importance-chart"), {
        type: "bar",
        data: {
          labels: selected.map((row) => row.feature),
          datasets: [{ data: selected.map((row) => row.importance), backgroundColor: "#818cf8", borderRadius: 4 }],
        },
        options: { ...baseOptions(), indexAxis: "y", plugins: { ...baseOptions().plugins, legend: { display: false } }, scales: { x: { ticks: { color: textColor() }, grid: { color: gridColor() } }, y: { ticks: { color: textColor(), font: { size: 8 } }, grid: { display: false } } } },
      });
    };
    const drawCrossTable = (rows) => {
      const body = $("#cross-table-body");
      body.replaceChildren();
      if (!rows.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 5;
        cell.className = "table-empty";
        cell.textContent = "Run the two-dataset experiments to populate this table.";
        row.append(cell);
        body.append(row);
        return;
      }
      rows.forEach((item) => {
        const row = document.createElement("tr");
        const values = [
          `${item.train_dataset} → ${item.test_dataset}`,
          formatPercent(item.in_domain_accuracy),
          formatPercent(item.cross_dataset_accuracy),
          `${Number(item.accuracy_drop_percentage_points).toFixed(1)} pp`,
          "Different datasets; separate in-domain and transfer evaluations",
        ];
        values.forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.append(cell);
        });
        body.append(row);
      });
    };
    const loadResults = async () => {
      destroyCharts();
      setStatus("Loading saved experiment results…");
      try {
        const response = await fetch(`/api/results/${encodeURIComponent(selector.value)}`);
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Could not load results.");
        drawAblation(payload.ablation_comparison);
        drawResolution(payload.resolution_study);
        drawConfusion(payload.metrics);
        drawRoc(payload.metrics);
        const diagnosticProtocol = payload.diagnostics.evaluation_protocol === "official_test"
          ? "official test split"
          : payload.diagnostics.evaluation_protocol === "internal_train_holdout"
            ? "internal holdout from train records"
            : "protocol unavailable";
        drawRobustness(payload.robustness, diagnosticProtocol);
        drawFrequency(payload.frequency_ablation, diagnosticProtocol);
        drawImportance(payload.feature_importance);
        drawCrossTable(payload.cross_dataset_generalization);
        drawProvenance(payload.metrics, payload.diagnostics, payload.dataset_id);
        drawThresholdComparison(payload.metrics);
        drawFailureGallery(payload.diagnostics.failure_cases || []);
        const spectralImage = $("#spectral-image");
        const spectralEmpty = $("#spectral-empty");
        spectralImage.hidden = true;
        spectralImage.onload = () => { spectralImage.hidden = false; spectralEmpty.hidden = true; };
        spectralImage.onerror = () => { spectralImage.hidden = true; spectralEmpty.hidden = false; };
        $("#spectral-link").href = payload.assets.spectral_analysis;
        spectralImage.src = payload.assets.spectral_analysis;
        const hasOptional = Object.values(payload.available).some(Boolean);
        setStatus(
          hasOptional
            ? `Showing saved metrics and experiments for ${payload.dataset_id}.`
            : `Test metrics loaded for ${payload.dataset_id}; run all experiments to populate comparison charts.`,
          "ready",
        );
      } catch (error) {
        setStatus(error instanceof Error ? error.message : "Could not load experiment results.", "error");
      }
    };
    selector.addEventListener("change", loadResults);
    loadResults();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initializeTheme();
    initializeNavigation();
    initializeMotion();
    initializeDetector();
    initializeDipLab();
    initializeAnalysis();
  });
})();
