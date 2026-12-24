export const readSession = () => {try{return JSON.parse(sessionStorage.getItem('staywise-session')||'null')}catch{return null}}
export const authHeaders = () => readSession()?.token ? {Authorization:'Bearer '+readSession().token} : {}
export function saveSession(value){if(value)sessionStorage.setItem('staywise-session',JSON.stringify(value));else sessionStorage.removeItem('staywise-session');window.dispatchEvent(new Event('staywise-session'))}
