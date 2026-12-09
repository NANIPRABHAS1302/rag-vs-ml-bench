import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#070709",
        panel: "#101014",
        elevated: "#18181f",
        crimson: "#ef233c",
      },
    },
  },
  plugins: [],
};

export default config;
