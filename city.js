// The town search on the live forecast page.
//
// People type their town and pick it from the suggestions. places.json names the nearest
// forecast city for every place, and cities.json, which the daily job writes, holds every
// city's forecast. It all happens in the browser: nothing typed here is sent anywhere.
"use strict";

(() => {
  const input = document.getElementById("place");
  const list = document.getElementById("suggestions");
  const output = document.getElementById("city");
  const unitButtons = [...document.querySelectorAll("[data-units]")];
  const MAX_SUGGESTIONS = 8;
  const SOON_DAYS = 2; // how far ahead the table of single steps goes
  const SVG = "http://www.w3.org/2000/svg";
  const MINUS = "−";
  const COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const UNITS = {
    metric: {
      degree: "°C",
      temperature: (celsius) => celsius,
      difference: (kelvin) => kelvin,
      wind: (kmh) => kmh,
      windLabel: "km/h",
      pressure: (hpa) => hpa.toFixed(0),
      pressureLabel: "hPa",
    },
    us: {
      degree: "°F",
      temperature: (celsius) => (celsius * 9) / 5 + 32,
      difference: (kelvin) => (kelvin * 9) / 5,
      wind: (kmh) => kmh / 1.609344,
      windLabel: "mph",
      pressure: (hpa) => (hpa * 0.02953).toFixed(2),
      pressureLabel: "inHg",
    },
  };
  const countryNames =
    typeof Intl.DisplayNames === "function"
      ? new Intl.DisplayNames(["en"], { type: "region" })
      : null;

  let places = null; // the place list, once asked for
  let cities = null; // the city forecasts, once asked for
  let shown = null; // what is on show, to draw it again in other units
  let units = "metric";
  let drawnWidth = 0; // the width the forecast was last drawn at

  // lower case and without accents, the way the place list was made
  function normalize(text) {
    return text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().trim();
  }

  function country(code) {
    try {
      return (countryNames && countryNames.of(code)) || code;
    } catch {
      return code;
    }
  }

  function label(name, region, code) {
    const parts = [name];
    if (region && region !== name) parts.push(region);
    parts.push(country(code));
    return parts.join(", ");
  }

  async function load(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response.json();
  }

  function loadPlaces() {
    places ??= load("places.json").then((table) =>
      table.places.map(([name, other, region, code, city, km]) => ({
        name,
        region,
        code,
        city,
        km,
        label: label(name, region, code),
        keys: other ? [normalize(name), normalize(other)] : [normalize(name)],
        where: normalize(`${region} ${country(code)} ${code}`),
      })),
    );
    return places;
  }

  function loadCities() {
    cities ??= load("cities.json");
    return cities;
  }

  // 0 for the whole name, 1 for its start, 2 for the start of a later word, 3 for no match
  function tier(key, query) {
    if (key === query) return 0;
    if (key.startsWith(query)) return 1;
    if (key.includes(` ${query}`) || key.includes(`-${query}`)) return 2;
    return 3;
  }

  // Places whose name matches what was typed, biggest first within each tier. Anything after
  // a comma narrows them down by region or country, as in "Waterloo, Iowa".
  function search(all, text) {
    const [namePart, ...rest] = text.split(",");
    const query = normalize(namePart);
    const within = normalize(rest.join(" ")).split(/\s+/).filter(Boolean);
    if (!query) return [];
    const tiers = [[], [], []];
    for (const place of all) {
      const best = Math.min(...place.keys.map((key) => tier(key, query)));
      if (best === 3 || tiers[best].length === MAX_SUGGESTIONS) continue;
      if (within.every((word) => place.where.includes(word))) tiers[best].push(place);
    }
    return tiers.flat().slice(0, MAX_SUGGESTIONS);
  }

  function suggest(found) {
    if (!found.length && normalize(input.value)) {
      const item = document.createElement("li");
      item.className = "small";
      item.textContent = "No place of over 15,000 people by that name. Try a bigger town nearby.";
      list.replaceChildren(item);
      return;
    }
    list.replaceChildren(
      ...found.map((place) => {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = place.label;
        button.addEventListener("click", () => choose(place));
        item.append(button);
        return item;
      }),
    );
  }

  function subheading(text) {
    const element = document.createElement("h4");
    element.textContent = text;
    return element;
  }

  function paragraph(text, className) {
    const element = document.createElement("p");
    element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  async function choose(place) {
    input.value = place.label;
    list.replaceChildren();
    history.replaceState(null, "", `#${encodeURIComponent(place.label)}`);
    try {
      shown = { place, data: await loadCities() };
      show();
    } catch {
      output.replaceChildren(paragraph("The city forecasts could not be loaded. Try again later."));
    }
  }

  function degrees(value) {
    const rounded = Math.round(value);
    return rounded < 0 ? `${MINUS}${-rounded}°` : `${rounded}°`;
  }

  function signed(value) {
    const rounded = Math.round(value);
    if (rounded > 0) return `+${rounded}°`;
    return rounded < 0 ? `${MINUS}${-rounded}°` : "0°";
  }

  function mean(values) {
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  // the average speed, and the compass point of the average wind
  function averageWind(speeds, froms) {
    let east = 0;
    let north = 0;
    speeds.forEach((speed, i) => {
      const angle = (froms[i] * Math.PI) / 180;
      east -= speed * Math.sin(angle);
      north -= speed * Math.cos(angle);
    });
    const from = ((Math.atan2(-east, -north) * 180) / Math.PI + 360) % 360;
    return { speed: mean(speeds), from: COMPASS[Math.round(from / 45) % 8] };
  }

  // The forecast days in the city's own time zone, each with the steps that fall in it.
  function localDays(times, zone) {
    const dayKey = new Intl.DateTimeFormat("en-CA", {
      timeZone: zone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    });
    const dayLabel = new Intl.DateTimeFormat("en-GB", {
      timeZone: zone,
      weekday: "short",
      day: "numeric",
      month: "short",
    });
    const shortLabel = new Intl.DateTimeFormat("en-GB", {
      timeZone: zone,
      weekday: "short",
      day: "numeric",
    });
    const dayNumber = new Intl.DateTimeFormat("en-GB", { timeZone: zone, day: "numeric" });
    const days = new Map();
    times.forEach((time, step) => {
      const key = dayKey.format(time);
      if (!days.has(key)) {
        days.set(key, {
          label: dayLabel.format(time),
          short: shortLabel.format(time),
          number: dayNumber.format(time),
          steps: [],
        });
      }
      days.get(key).steps.push(step);
    });
    return [...days.values()];
  }

  function svg(tag, attributes, text) {
    const element = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  // Temperature every step, with the usual temperature dashed behind it, drawn at the width
  // it is shown at so that its text stays readable on a phone.
  function chart(city, days, unit) {
    const width = Math.max(320, Math.min(720, output.clientWidth || 720));
    const height = 240;
    const left = 44;
    const right = 12;
    const top = 28;
    const bottom = 28;
    const forecast = city.temperature.map(unit.temperature);
    const usual = city.usual.map(unit.temperature);
    const low = Math.min(...forecast, ...usual);
    const high = Math.max(...forecast, ...usual);
    const tick = [1, 2, 5, 10, 20].find((size) => (high - low) / size <= 5) ?? 20;
    const bottomValue = Math.floor(low / tick) * tick;
    const topValue = Math.ceil(high / tick) * tick || bottomValue + tick;
    const steps = forecast.length;
    const x = (step) => left + ((step + 0.5) / steps) * (width - left - right);
    const y = (value) =>
      top + ((topValue - value) / (topValue - bottomValue || 1)) * (height - top - bottom);

    const picture = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      style: `max-width: ${width}px`,
      role: "img",
      "aria-label": `Temperature forecast for ${city.name} every ${24 / days.stepsPerDay} hours`,
    });
    for (let value = bottomValue; value <= topValue + 1e-9; value += tick) {
      picture.append(
        svg("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" }),
        svg("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, degrees(value)),
      );
    }
    days.list.forEach((day, i) => {
      const first = day.steps[0];
      const last = day.steps[day.steps.length - 1];
      if (i > 0) {
        const edge = (x(first - 1) + x(first)) / 2;
        picture.append(svg("line", { x1: edge, x2: edge, y1: top, y2: height - bottom, class: "day" }));
      }
      if (day.steps.length === days.stepsPerDay) {
        const middle = (x(first) + x(last)) / 2;
        const text = x(last) - x(first) > 40 ? day.short : day.number;
        picture.append(svg("text", { x: middle, y: height - 8, "text-anchor": "middle" }, text));
      }
    });
    const path = (values) => values.map((value, step) => `${step ? "L" : "M"}${x(step)},${y(value)}`).join("");
    picture.append(
      svg("path", { d: path(usual), class: "usual" }),
      svg("path", { d: path(forecast), class: "forecast" }),
      svg("line", { x1: left, x2: left + 24, y1: 12, y2: 12, class: "forecast" }),
      svg("text", { x: left + 30, y: 16 }, `Forecast, ${unit.degree}`),
      svg("line", { x1: left + 150, x2: left + 174, y1: 12, y2: 12, class: "usual" }),
      svg("text", { x: left + 180, y: 16 }, width < 520 ? "Usual" : "Usual for the time of year and day"),
    );
    return picture;
  }

  function table(head, rows) {
    const element = document.createElement("table");
    const headRow = element.createTHead().insertRow();
    for (const text of head) {
      const cell = document.createElement("th");
      cell.textContent = text;
      headRow.append(cell);
    }
    const body = element.createTBody();
    for (const cells of rows) {
      const row = body.insertRow();
      for (const text of cells) row.insertCell().textContent = text;
    }
    // a narrow screen scrolls the table sideways rather than squeezing it
    const wrapper = document.createElement("div");
    wrapper.className = "table-wrap";
    wrapper.append(element);
    return wrapper;
  }

  // what both tables say about some steps: the difference from usual, the wind, the pressure
  function averages(city, steps, unit) {
    const pick = (values) => steps.map((step) => values[step]);
    const wind = averageWind(pick(city.wind), pick(city.from));
    return [
      signed(unit.difference(mean(steps.map((step) => city.temperature[step] - city.usual[step])))),
      `${wind.from} ${Math.round(unit.wind(wind.speed))} ${unit.windLabel}`,
      `${unit.pressure(mean(pick(city.pressure)))} ${unit.pressureLabel}`,
    ];
  }

  // a forecast time on the city's own clock, like "Thu 10 Dec, 7 pm"
  function clock(zone) {
    const day = new Intl.DateTimeFormat("en-GB", {
      timeZone: zone,
      weekday: "short",
      day: "numeric",
      month: "short",
    });
    const time = new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      hour: "numeric",
      minute: "2-digit",
    });
    return (when) => {
      const parts = Object.fromEntries(time.formatToParts(when).map(({ type, value }) => [type, value]));
      const minutes = parts.minute === "00" ? "" : `:${parts.minute}`;
      return `${day.format(when)}, ${parts.hour}${minutes} ${parts.dayPeriod.toLowerCase()}`;
    };
  }

  // the steps still to come over the next days, none once the forecast has run out
  function stepsAhead(times, stepsPerDay) {
    const now = Date.now();
    const steps = times.map((_, step) => step).filter((step) => times[step].getTime() > now);
    return steps.slice(0, SOON_DAYS * stepsPerDay);
  }

  function stepTable(city, times, steps, unit) {
    const format = clock(city.timezone);
    return table(
      ["Time", "Temperature", "Vs usual", "Wind", "Pressure"],
      steps.map((step) => [
        format(times[step]),
        degrees(unit.temperature(city.temperature[step])),
        ...averages(city, [step], unit),
      ]),
    );
  }

  function dailyTable(city, days, unit) {
    const whole = days.list.filter((day) => day.steps.length === days.stepsPerDay);
    return table(
      ["Day", "Low", "High", "Vs usual", "Wind", "Pressure"],
      whole.map((day) => {
        const temperatures = day.steps.map((step) => unit.temperature(city.temperature[step]));
        return [
          day.label,
          degrees(Math.min(...temperatures)),
          degrees(Math.max(...temperatures)),
          ...averages(city, day.steps, unit),
        ];
      }),
    );
  }

  function show() {
    const { place, data } = shown;
    const city = data.cities[place.city];
    const unit = UNITS[units];
    const start = Date.parse(`${data.start}:00:00Z`);
    const hour = 3600 * 1000;
    const times = city.temperature.map((_, step) => new Date(start + (step + 1) * data.step_hours * hour));
    const days = { list: localDays(times, city.timezone), stepsPerDay: 24 / data.step_hours };
    const heading = document.createElement("h3");
    heading.textContent = label(city.name, city.region, city.country);
    const parts = [heading];
    if (place.km > 0) {
      parts.push(
        paragraph(`${city.name} is the nearest city with a forecast to ${place.label}, ${place.km} km away.`),
      );
    }
    const ahead = stepsAhead(times, days.stepsPerDay);
    if (ahead.length) {
      parts.push(
        subheading(`Next ${SOON_DAYS} days, every ${data.step_hours} hours`),
        stepTable(city, times, ahead, unit),
      );
    }
    parts.push(
      subheading(`All ${times.length / days.stepsPerDay} days`),
      chart(city, days, unit),
      dailyTable(city, days, unit),
      paragraph(
        `Days and times are ${city.name}'s local time. Low and high are the lowest and highest of the ` +
          "four forecast times each day, so the real ones are usually a little further apart.",
        "small",
      ),
    );
    output.replaceChildren(...parts);
    drawnWidth = output.clientWidth;
  }

  input.addEventListener("focus", () => {
    loadPlaces().catch(() => {});
  });
  input.addEventListener("input", async () => {
    try {
      suggest(search(await loadPlaces(), input.value));
    } catch {
      output.replaceChildren(paragraph("The list of places could not be loaded. Try again later."));
    }
  });
  input.addEventListener("keydown", (event) => {
    const first = list.querySelector("button");
    if (event.key === "Enter" && first) {
      event.preventDefault();
      first.click();
    } else if (event.key === "ArrowDown" && first) {
      event.preventDefault();
      first.focus();
    } else if (event.key === "Escape") {
      list.replaceChildren();
    }
  });
  list.addEventListener("keydown", (event) => {
    const buttons = [...list.querySelectorAll("button")];
    const at = buttons.indexOf(document.activeElement);
    if (event.key === "ArrowDown" && at < buttons.length - 1) {
      event.preventDefault();
      buttons[at + 1].focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      (at > 0 ? buttons[at - 1] : input).focus();
    } else if (event.key === "Escape") {
      list.replaceChildren();
      input.focus();
    }
  });
  for (const button of unitButtons) {
    button.addEventListener("click", () => {
      units = button.dataset.units;
      for (const other of unitButtons) other.setAttribute("aria-pressed", String(other === button));
      if (shown) show();
    });
  }

  // draw again when the space for the forecast gets wider or narrower, as on turning a phone
  let resizing = null;
  new ResizeObserver(() => {
    clearTimeout(resizing);
    resizing = setTimeout(() => {
      if (shown && output.clientWidth !== drawnWidth) show();
    }, 150);
  }).observe(output);

  // a link to a place, as the address bar shows after picking one, opens its forecast
  if (location.hash.length > 1) {
    const wanted = decodeURIComponent(location.hash.slice(1));
    loadPlaces()
      .then((all) => {
        const place = all.find((candidate) => candidate.label === wanted);
        if (place) choose(place);
      })
      .catch(() => {});
  }
})();
