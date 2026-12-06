pragma Singleton
import QtQuick

QtObject {
    property bool dark: true

    // Typography
    readonly property string family: "Microsoft YaHei UI"
    readonly property string monoFamily: "Cascadia Mono"

    // Surface hierarchy (Style A: Modern Dark Tactical HUD + Crisp Light Desktop)
    readonly property color canvas: dark ? "#0E1419" : "#F2F5F8"
    readonly property color panel: dark ? "#151E26" : "#FFFFFF"
    readonly property color panelElevated: dark ? "#1A252F" : "#F8FAFC"
    readonly property color sidebar: dark ? "#121A21" : "#F6F8FA"
    readonly property color inset: dark ? "#1C2731" : "#EEF2F6"
    readonly property color surfaceHover: dark ? "#24323F" : "#E4EBF2"

    // Borders & hairlines
    readonly property color line: dark ? "#253441" : "#DCE4EC"
    readonly property color lineSubtle: dark ? "#1D2A35" : "#EAEFF4"

    // Text hierarchy
    readonly property color ink: dark ? "#EDF3F7" : "#13222C"
    readonly property color muted: dark ? "#90A4B4" : "#5A6F7D"
    readonly property color faint: dark ? "#607687" : "#7E92A0"

    // Semantic accents
    readonly property color accent: dark ? "#2EE6B8" : "#0A8470"
    readonly property color accentSoft: dark ? "#12332E" : "#E3F5F0"
    readonly property color accentText: dark ? "#06241F" : "#FFFFFF"
    readonly property color danger: dark ? "#F26D6D" : "#C9423B"
    readonly property color dangerSoft: dark ? "#361E23" : "#FCECEC"
    readonly property color amber: dark ? "#F2B950" : "#A6731E"
    readonly property color amberSoft: dark ? "#322816" : "#FDF3E0"
    readonly property color info: dark ? "#5FA8F5" : "#2563EB"
    readonly property color infoSoft: dark ? "#162A3E" : "#EBF3FE"

    // Hero recommendation surface
    readonly property color hero: dark ? "#10322E" : "#103A34"
    readonly property color heroStart: dark ? "#113832" : "#113D37"
    readonly property color heroEnd: dark ? "#15232E" : "#172D38"
    readonly property color heroBorder: dark ? "#246B5D" : "#1E6659"
    readonly property color heroInk: "#F0FBF7"
    readonly property color heroMuted: "#A5D6C9"

    // Geometry tokens
    readonly property int radiusSm: 6
    readonly property int radiusMd: 10
    readonly property int radiusLg: 14
    readonly property int radiusPill: 999
    readonly property int spaceXs: 4
    readonly property int spaceSm: 8
    readonly property int spaceMd: 12
    readonly property int spaceLg: 16

    function toneColor(tone) {
        if (tone === "danger") return danger
        if (tone === "success") return accent
        if (tone === "warning") return amber
        if (tone === "info") return info
        return muted
    }

    function toneSoft(tone) {
        if (tone === "danger") return dangerSoft
        if (tone === "success") return accentSoft
        if (tone === "warning") return amberSoft
        if (tone === "info") return infoSoft
        return inset
    }
}
