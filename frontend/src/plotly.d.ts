declare module 'plotly.js/lib/core' {
  const plotly: typeof import('plotly.js') & { register: (modules: unknown[]) => void }
  export default plotly
}

declare module 'plotly.js/lib/bar' {
  const bar: unknown
  export default bar
}
