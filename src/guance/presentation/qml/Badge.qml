import QtQuick

Rectangle {
    id: badge
    property string text: ""
    property string tone: "neutral"
    property bool onDark: false
    implicitHeight: 24
    implicitWidth: labelRow.implicitWidth + 18
    radius: Theme.radiusPill
    color: onDark ? "#1C463E" : Theme.toneSoft(tone)
    border.width: 1
    border.color: onDark ? "#2E6D60" : Qt.rgba(Theme.toneColor(tone).r, Theme.toneColor(tone).g, Theme.toneColor(tone).b, 0.35)

    Row {
        id: labelRow
        anchors.centerIn: parent
        spacing: 5
        Rectangle {
            width: 6
            height: 6
            radius: 3
            anchors.verticalCenter: parent.verticalCenter
            color: badge.onDark ? "#67F0CA" : Theme.toneColor(badge.tone)
        }
        Text {
            id: label
            text: badge.text
            color: badge.onDark ? "#E7FAF4" : Theme.toneColor(badge.tone)
            font.family: Theme.family
            font.pixelSize: 11
            font.weight: Font.Medium
            textFormat: Text.PlainText
        }
    }
}
