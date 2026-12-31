/** Numbers for people. A missing value is a dash, never a zero. */
export const NONE = '–'

export function num(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NONE
  return value.toLocaleString('en-GB', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

export const kw = (v: number | null | undefined) => num(v, v !== null && v !== undefined && Math.abs(v) >= 10 ? 1 : 2)
export const degC = (v: number | null | undefined) => num(v, 1)
export const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined ? NONE : `${num(v, digits)}%`)
export const signed = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? NONE : `${v > 0 ? '+' : v < 0 ? '−' : ''}${num(Math.abs(v), digits)}`
export const count = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString('en-GB')} ${n === 1 ? one : many}`

const WORDS: Record<string, string> = {
  EMPTY_ROOM_LOAD: 'Load in an empty room',
  UNEXPECTED_CONSUMPTION: 'Unexpected consumption',
  HVAC_INEFFICIENCY: 'Heating or cooling inefficiency',
  SENSOR_FAULT: 'Sensor fault',
  OTHER: 'Other deviation',
  FALSE_POSITIVE: 'False alarm',
  SET_SETPOINT: 'Change setpoint',
  HVAC_REDUCE: 'Reduce heating and cooling',
  HVAC_OFF: 'Heating and cooling off',
  LIGHTING_OFF: 'Lights off while empty',
  NO_ACTION: 'No action',
  SCHEDULE_SHIFT: 'Shift schedule',
  RULE_BASED: 'Rule-based',
  OPTIMISATION: 'Optimiser',
  AGENTIC: 'AI agent',
  HVAC: 'Heating and cooling, next hours',
  HVAC_SCHEDULE: 'Heating and cooling, 24 h schedule',
  LIGHTING: 'Lighting',
  AUTO_WITHIN_LIMITS: 'Automatic within limits',
  RECOMMEND: 'Recommend, a person approves',
  MEASURED_COUNT: 'measured count',
  MEASURED_PRESENCE: 'measured presence',
  SYNTHETIC_SCHEDULE: 'synthetic schedule',
}

/** Contract word to plain words. */
export function words(code: string | null | undefined): string {
  if (!code) return NONE
  return WORDS[code] ?? code.charAt(0) + code.slice(1).toLowerCase().replaceAll('_', ' ')
}

const ALGORITHMS: Record<string, string> = {
  lstm: 'LSTM', gru: 'GRU', cnn_lstm: 'CNN-LSTM', transformer: 'Transformer', random_forest: 'Random forest',
  xgboost: 'XGBoost', linear: 'Linear', ensemble: 'Ensemble', autoencoder: 'Autoencoder', lstm_autoencoder: 'LSTM autoencoder',
  isolation_forest: 'Isolation forest', one_class_svm: 'One-class SVM', threshold: 'Threshold',
  rc: 'Thermal network (RC)', pi: 'Zone controller (PI)',
}
export const algorithm = (id: string) => ALGORITHMS[id] ?? id

/** "electric_power_gross" to "electric power gross". */
export const pointName = (type: string) => type.replaceAll('_', ' ').replace(/^(.*) resid$/, '$1, off its expected value')
/** "Room 3, Room 4 and Room 5" */
export const list = (items: string[]) => new Intl.ListFormat('en-GB').format(items)
