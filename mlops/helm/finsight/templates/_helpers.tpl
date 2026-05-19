{{/* helm/finsight/templates/_helpers.tpl */}}

{{- define "finsight.fullname" -}}
{{- printf "%s-%s" .Release.Name .Values.global.environment | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "finsight.labels" -}}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
app.kubernetes.io/name: finsight
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/part-of: finsight-ai
environment: {{ .Values.global.environment }}
{{- end }}

{{- define "finsight.selectorLabels" -}}
app.kubernetes.io/name: finsight
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
