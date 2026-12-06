import QtQuick
import QtQuick.Controls.Basic

Button {
    id: control
    property bool primary: false
    property bool danger: false
    property bool subtle: false
    property string symbol: ""
    implicitHeight: 34
    implicitWidth: contentItem.implicitWidth + horizontalPadding * 2
    horizontalPadding: 14
    verticalPadding: 6
    font.family: Theme.family
    font.pixelSize: 13
    font.weight: Font.DemiBold
    focusPolicy: Qt.StrongFocus
    Accessible.role: Accessible.Button
    Accessible.name: text
    opacity: enabled ? 1.0 : (primary ? 0.85 : 0.45)
    hoverEnabled: true

    contentItem: Text {
        text: (control.symbol ? control.symbol + " " : "") + control.text
        font: control.font
        color: control.primary ? (control.enabled ? Theme.accentText : Theme.muted)
             : control.danger ? Theme.danger
             : Theme.ink
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }

    background: Rectangle {
        radius: Theme.radiusSm + 2
        color: control.primary
            ? (!control.enabled ? Theme.inset
               : control.down ? Qt.darker(Theme.accent, 1.14)
               : control.hovered ? Qt.lighter(Theme.accent, 1.07)
               : Theme.accent)
            : control.danger
                ? (control.down
                   ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, Theme.dark ? 0.28 : 0.18)
                   : control.hovered
                     ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, Theme.dark ? 0.20 : 0.13)
                     : Theme.dangerSoft)
                : control.subtle
                    ? (control.down ? Theme.inset : control.hovered ? Theme.surfaceHover : "transparent")
                    : (control.down ? Theme.inset : control.hovered ? Theme.surfaceHover : Theme.panelElevated)
        border.width: control.visualFocus ? 2
                    : (control.primary ? (control.enabled ? 0 : 1)
                       : (control.subtle && !control.hovered ? 0 : 1))
        border.color: control.visualFocus ? Theme.accent
                    : control.danger ? Qt.rgba(Theme.danger.r, Theme.danger.g, Theme.danger.b, control.hovered ? 0.72 : 0.42)
                    : Theme.line
        Behavior on color { ColorAnimation { duration: 130 } }
        Behavior on border.color { ColorAnimation { duration: 130 } }
    }
}
